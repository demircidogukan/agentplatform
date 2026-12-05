# Parlant 4 ("Compass" motoru) — bir mesaj geldiğinde ne oluyor?

Kaynak: projede kurulu `parlant==4.0.9`, `backend/.venv/Lib/site-packages/parlant/core/engines/compass/`.
Aşağıdaki her adımın yanında kaynak dosyası var; bu klasördeki `parlant_mw/` aynı akışı
LangChain `AgentMiddleware` olarak yeniden kuruyor.

---

## 0. Model rotaları (hangi iş hangi modele gidiyor)

Parlant her LLM/embedding çağrısını bir **rota** adıyla yapar; rota → model eşlemesi
yapılandırılır. OpenRouter adaptörünün varsayılanları
(`adapters/nlp/openrouter_service.py`):

| Rota | Tür | Ne yapar | OpenRouter varsayılanı |
|---|---|---|---|
| `react` | sohbet + tool calling | Cevabı yazar, tool çağırmaya karar verir (ana döngü) | `anthropic/claude-haiku-5.5` (effort high → `openai/gpt-6.1-terra`, max → `claude-sonnet-5.5`) |
| `matching.rank` (LLM) | JSON şemalı | Her kural için **ayrı** istek: 1–5 alaka puanı (`{tldr, s}`), ≥4 geçer | `openai/gpt-oss-20b:nitro`, `provider.sort=latency` |
| `matching.rank` (decision) | **Jev** – OpenRouter Decisions API | Tüm kurallar **tek istekte**: her kural bir evet/hayır sorusu, olasılık ≥0.5 geçer | `~typesafe/jev-latest` (`/api/alpha/decisions`) |
| `matching.distill` | JSON şemalı | 4.0.9'da rota tanımlı ama çekirdekte çağrılmıyor | `openai/gpt-oss-120b:nitro` |
| `review.tools`, `review.message` | JSON şemalı | Tool çağrısını / taslak mesajı kurallara karşı denetler (`{breaches_or_discrepancies, adjusted_reasoning}`) | `openai/gpt-5.6-terra`, reasoning=medium |
| `compaction` | JSON şemalı | Uzun oturumu özetler | review ile aynı aile |
| `indexing` | JSON şemalı | **Başlangıçta, çevrimdışı**: kurala başlık, `signals`/`anti_signals` örnek cümleleri ve "başka kurallara atıf yapıyor mu" bayrağı üretir | `openai/gpt-5.6-terra` |
| `embedding.rules` / `.tools` / `.tag` / `.glossary` / `.canned-responses` | embedding | Kural/tool/terim geri çağırma | `openai/text-embedding-3-small` |
| `moderation.customer` / `.agent` | moderasyon | Müşteri mesajı / ajan mesajı filtresi (opsiyonel) | OpenRouter'da yok, ayrıca bağlanır |
| `tokenizer` | — | Token tahmini (compaction eşiği) | `gpt-5` tiktoken |

`backend/app/models_config.py` bu rotaları 4 role indiriyor: **Reply** (`react`),
**Rule matching** (`matching.*`, + decision model = Jev), **Other** (`review.*`,
`compaction`, `indexing`), **Embeddings** (`embedding.*`).

---

## 1. Başlangıç (mesajdan önce, bir kere)

1. **Indexing** (`services/indexing/*`, rota `indexing`): her kural için LLM;
   - `rule_title_proposer` → başlık,
   - `rule_signal_proposer` → `signals` (kuralın tetiklendiği örnek müşteri cümleleri) ve `anti_signals` (benzer görünen ama tetiklememesi gereken cümleler),
   - `rule_relativity_proposer` → `references_other_policies` (ör. "desteklemediğimiz her şey için…").
2. **Recaller eğitimi** (`matching/rule_recaller.py::retrain`, rota `embedding.rules`):
   kural içeriği + signal + anti_signal metinleri gömülür; merkez (centroid) çıkarılıp
   birim vektöre çevrilir; **her kural için küçük bir lojistik regresyon** eğitilir
   (pozitif = kendi içeriği/sinyalleri, negatif = kendi anti-sinyalleri ya da diğer
   kuralların vektörleri). `[__pin__]` önekli sinyaller "kesin tetikle" örnekleri olur
   (kosinüs > 0.9).
3. Oturum açılınca `engine.initialize`: sistem prompt'u önbelleğe ısıtılır (cache warm-up).

---

## 2. Mesaj geldiğinde (`engine.py::CompassEngine.process`)

```
müşteri mesajı
  │  (sessions.py) moderation.customer  ── bayraklanırsa mesaj "censored" işaretlenir
  ▼
[1] context yükle  ─ ajan, müşteri, oturum, event geçmişi (compaction özeti varsa öncesi atılır)
[2] gecikme (optimization_policy.get_process_delay) – art arda gelen mesajları birleştirmek için
[3] hook: on_acknowledging → STATUS "acknowledged" → hook: on_acknowledged
[4] match_early: kodla yazılmış (Python) erken kural değerlendiricileri (bütçe vb.)
[5] cost-control kapısı
[6] +0.3 sn sonra STATUS "processing: Thinking"
[7] hook: on_preparing  (BAIL = dur, RESOLVE = eşleştirmeyi atla, direkt cevap)
[8] matcher.preload  ─ context variables + tüm kurallar + oturumun "discovered" kümesi
[9] matcher.fill     ─ ★ KURAL EŞLEŞTİRME + TOOL SEÇİMİ + GLOSSARY (paralel)
[10] responder.respond ─ ★ ReAct döngüsü (preamble → tool review → tool → yeniden eşleştirme → mesaj review → mesaj)
[11] STATUS "ready"
[12] finalize (arka planda): compaction gerekiyorsa özetle, discovered kümesini buda, bir sonraki tur için cache ısıt
```

### [9] `matcher.fill` — üç iş paralel (`matcher.py::_fill`)

**a) Kural eşleştirme** (`_match` → `_run_batches`)

1. LOW ağırlıklı kurallar eşleştirilmez, her zaman sistem prompt'unda durur
   (istisna: bağımlısı/önceliği/dışlaması/effort'u varsa).
2. Kalan her kural için **strateji** seçilir (`_get_strategy`) — effort × weight matrisi:

   | effort \ weight | LOW | MEDIUM | HIGH |
   |---|---|---|---|
   | min | RECALL | RECALL | RECALL |
   | low | RECALL | RECALL | RANK* |
   | medium | RECALL | RANK* | RANK |
   | high | RECALL | RANK | RANK |
   | max | RECALL | RANK | RANK |

   `*` = sadece batch decision modeli (Jev) varsa RANK, yoksa RECALL.
   Ayrıca etiketli, bağımlısı olan, öncelik/dışlama ilişkisi olan, tool'u olan (medium+),
   review isteyen, handler'ı olan, başka kurallara atıf yapan kural → **en az RANK**.
   Envanter ≤ 5 kural ise → **NONE** (embedding'e bile gitmeden direkt kabul).
3. **RECALL (embedding)** — `rule_recaller.py`, rota `embedding.rules`:
   sorgular = `[tüm konuşma (özet + her mesaj "customer: …")] + [her müşteri mesajı ayrı]`.
   Sorgular gömülür, merkez çıkarılır, her kuralın lojistik modeli skorlar; skorların
   **max**'ı eşiği (−0.5 marj) geçerse kural **discovered** kümesine girer.
   Discovered = oturum boyu yapışkan çalışma kümesi; prompt'ta "kullanıp kullanmamak
   senin kararın" diye render edilir. Bu bir "bu turda eşleşti" kararı **değildir**.
4. **RANK (LLM / Jev)** — `rule_ranker.py`, rota `matching.rank`:
   - Decision modeli varsa ve effort ≤ medium: **tek Jev isteği**; `state` = konuşma,
     her kural bir `noul` (Bernoulli) sorusu; `criteria.true/false` = kuralın signal/anti_signal örnekleri. Olasılık ≥ 0.5 → eşleşti.
   - Yoksa: **kural başına bir LLM isteği** (paralel fan-out, ortak prefix cache'lenir),
     şema `{tldr?, s: 1..5}`; s ≥ 4 → eşleşti. high/max effort'ta `tldr` gerekçesi istenir.
   RANK kuralları da aynı anda RECALL'a girer (discovered kümesinde değilse).
5. **Değerlendirme planı** (`evaluation_scheduler.py`): bağımlılıklara göre birden çok tur
   halinde koşar; 1. turdaki recall/rank pozitifleri sonraki turlara bağlam olur.
6. **İlişki çözümü** (`relational_resolver.py`), sırayla:
   - **entailment**: A eşleşti → B de eşleşir,
   - **dependency**: A, B'ye bağlı → B aktif değilse A düşer,
   - **exclusion**: A aktif → B tamamen yok sayılır (tool'ları da geri çekilir),
   - **priority**: ilişkisel (A > B) ya da sayısal (`priority` alanı, en yüksek kalır);
     kaybeden kural "bu turda UYGULAMA" notuyla render edilir.
7. Eşleşen kuralın `effort` alanı turun effort'unu yükseltebilir; `message_review`/
   `tool_review` bu turda review'u açar; `labels` oturuma damgalanır.

**b) Tool skoru** (`tool_recaller.py::prepare`, rota `embedding.tools`):
tool metni = `# ad / servis / açıklama / parametreler`; sorgular = tüm konuşma + son
müşteri mesajı; merkez çıkarılmış kosinüs, tool başına max.

**c) Glossary** (`glossary_recaller.py`, rota `embedding.glossary`):
yeni müşteri mesajlarında terim adı/eşanlamlısı **sözcüksel** geçiyorsa + mesaj başına
embedding top-10. Yapışkan oturum kümesi (max 30, 40'ta budanır). Terim sayısı küçükse
hepsi her zaman prompt'ta.

**d) Tool seçimi** (`ToolRecaller.select`, en fazla 16): önce bu turda eşleşen
kuralların tool'ları, sonra discovered kuralların tool'ları, sonra skora göre geri kalan.

### [10] Responder / ReAct döngüsü (`responder.py`, `loop/base_loop.py`)

Prompt iki katmanlı:

- **Sistem talimatı** (turda bir kez, cache'lenir): görev tanımı (15 maddelik
  davranış kuralı: kısa, "önce tepki sonra tek adım", prompt dışı bilgi verme,
  aynı dilde cevap, CONSEQUENTIAL tool'lar için onay al…), ajan kimliği, müşteri,
  context variables, glossary, **tüm discovered + statik kurallar** (ve bağlı tool'ları), hatırlatma.
- **Adım talimatı** (her adımda yeniden, son kullanıcı mesajının hemen önüne eklenir):
  eşleşen tool'ların açıklaması, **bu turda eşleşen kurallar**, örtüşen tool notu,
  tool sonucuyla yeni gelen terimler, önceliği kaybeden kurallar, canned response stil
  örnekleri, turn directive'leri, **preamble notu**, reviewer notu (yeniden deneme ise).

Her adım (`_run_step_internal`):

1. Adım talimatını kur → gerekirse **yeniden eşleştir** (`engine._refresh_state` → `matcher.update`):
   yalnızca çalışan tool'a `REEVALUATION` ilişkisiyle bağlı kurallar yeniden RANK edilir,
   tool'un döndürdüğü geçici kurallar (`ToolResult(rules=[…])`) eklenir, tool çıktısında
   geçen glossary terimleri eklenir, tool kataloğu yeniden seçilir.
2. `react` modeli stream edilir (`tools=seçilen katalog`, `tool_choice=auto`).
3. **Preamble** (`preambles.py`): ayrı bir model **değil**; react modelinin tool
   çağrısından hemen önce yazdığı metindir. `encourage()` modunda prompt'a not eklenir:
   - ilk tool'dan önce "tek kısa cümle: X'i kontrol ediyorum",
   - son kullanıcıya görünür mesajdan bu yana 15 sn geçtiyse yeni güncelleme,
   - daha erken ise "sessizce çalıştır".
   Çalışma zamanında da zorlanır: aralık dolmadıysa metin atılır, dolduysa **ilk cümleye
   kırpılıp** ayrı bir mesaj baloncuğu olarak, **tool'lar çalışmadan önce** yayınlanır.
4. Tool çağrısı varsa: STATUS "processing: Evaluating tools" →
   **tool review** (`reviewer.py`, rota `review.tools`) — effort ≠ min ve (review istendiyse
   veya `consequential` tool çağrıldıysa). Red → `adjusted_reasoning` adım notu olur,
   adım yeniden üretilir (`_SemanticFailure`, effort'a göre sınırlı sayıda).
   Onay → STATUS "processing: Running tools" → tool'lar çalışır → sonuç history'e → sonraki adım.
5. Tool çağrısı yoksa (mesaj adımı): **moderation.agent** (opsiyonel) → **message review**
   (rota `review.message`, istenmişse; kural ihlali, tool sonucu olmadan "yaptım" iddiası
   her zaman ihlal) → red ise yeniden üret, kabul ise mesaj yayınlanır, döngü biter.
6. Sınırlar: `agent.max_steps`; review/moderation retry bütçesi biterse **give-up** adımı
   (tool'suz, kuralsız son bir özür mesajı).

### [12] Tur sonrası

- **Compaction** (`compacter.py`, rota `compaction`): tahmini token ≥ eşik
  (min/low 24k, medium 32k, high 48k, max 64k) → özet üretilir, SYSTEM mesajı olarak
  yazılır; sonraki turlarda özet öncesi event'ler yüklenmez.
- **Discovered budama**: 30'u geçerse 20'ye indirilir (en az 10 müşteri mesajı arayla);
  atılan kural yalnızca atıldıktan **sonra** gelen bir mesajla geri dönebilir (anti-flapping).
- Bir sonraki tur için ranker prefix cache'i ısıtılır.

### Status event sırası (UI'a giden)

`acknowledged` → `processing "Thinking"` → [`processing "Evaluating tools"` →
(`"Reviewing tool use"`) → *preamble mesajı* → `"Running tools"` → tool event]* →
(`"Reviewing message"`) → **message** → `ready`.

---

## 3. LangChain'e eşleme (bu klasördeki `parlant_mw`)

| Parlant aşaması | Middleware kancası |
|---|---|
| indexing + recaller eğitimi | `ParlantMiddleware.ainit()` (bir kere) |
| acknowledged, preload, fill (recall + rank + ilişkiler + tool/glossary) | `abefore_agent` |
| sistem + adım talimatı, tool kataloğu, preamble, tool review, message review, retry | `awrap_model_call` |
| "Running tools", tool event, tool-dönen kurallar | `awrap_tool_call` |
| tool sonrası yeniden eşleştirme (`matcher.update`) | `abefore_model` (2. adımdan itibaren) |
| ready, compaction, discovered budama | `aafter_agent` |

Olaylar `langgraph.config.get_stream_writer()` ile `stream_mode="custom"` kanalına yazılır;
kullanıcı arayüzü yok, tüketen backend ne isterse yapar.

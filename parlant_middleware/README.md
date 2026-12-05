# parlant_mw — Parlant 4 turn pipeline as a LangChain middleware

Parlant'ın nasıl çalıştığı (aşama aşama, hangi model): **[PARLANT_PIPELINE.md](PARLANT_PIPELINE.md)**.

Backend-only: arayüz yok. Her aşama LangGraph'ın `custom` stream kanalına olay yazar.

## Kurulum

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv -r requirements.txt
```

`OPENROUTER_API_KEY` ortamda ya da `../backend/.env` içinde olmalı.

## Kullanım

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from parlant_mw import ParlantMiddleware, Rule, Relationship, Term, ContextVariable, Weight

mw = ParlantMiddleware(
    rules=[
        Rule(id="balance", condition="the customer asks about their balance",
             content="Look it up with get_balance.", tools=["get_balance"]),
        Rule(id="lost_card", condition="a card was lost or stolen", content="...",
             tools=["list_cards", "block_card"], weight=Weight.HIGH, tool_review=True),
    ],
    relationships=[Relationship("priority", source="no_investment", target="crypto")],
    terms=[Term(id="fast", name="FAST", description="Instant 24/7 transfer system")],
    context_variables=[ContextVariable("customer_name", lambda ctx: ctx["name"])],
    agent_name="Mavi", agent_description="Mavi Bank's support assistant.",
    index_cache_path=".index_cache.json",
)

agent = create_agent(model=mw.react_model, tools=[...], middleware=[mw],
                     checkpointer=InMemorySaver())   # checkpointer = oturum hafızası (discovered set, özet)

async for event in agent.astream({"messages": [{"role": "user", "content": "..."}]},
                                 config={"configurable": {"thread_id": "s1"}},
                                 context={"name": "Deniz"}, stream_mode="custom"):
    ...  # {"parlant": "status" | "model_call" | "stage" | "preamble" | "tool_call" | "tool_result" | "review" | "message", ...}
```

Kullanıcıya gösterilecek metinler: `preamble` (tool'lar çalışmadan önce) ve `message`.
`stream_mode="messages"` ham token'ları verir; middleware'in bastırdığı/kırptığı
preamble metinleri orada da görünür, bu yüzden kullanıcıya `custom` kanalını gösterin.

Aynı olaylar `astream_events(version="v2")` ile de gelir: `on_custom_event`, adı
`parlant.<kind>` (ör. `parlant.preamble`), `data` aynı sözlük. LangChain'in kendi
`on_tool_start` / `on_tool_end` / `on_tool_error` olaylarıyla aynı akışta, doğru sırada:

```python
async for ev in agent.astream_events(inp, config=config, version="v2"):
    if ev["event"] == "on_custom_event" and ev["name"] == "parlant.preamble":
        print(ev["data"]["text"])          # tool'dan önce
    elif ev["event"] == "on_tool_start":
        ...
```

Tüketici tool'u "consequential" yapmak için: `tool.metadata = {"consequential": True}`
ya da `consequential_tools=["block_card"]`. Tool, bu tur için kural döndürebilir:
`@tool(response_format="content_and_artifact")` ile artifact `{"rules": [{"content": "..."}]}`.

## Modeller

`ModelRoutes` (varsayılanlar Parlant'ın OpenRouter varsayılanları):

| alan | Parlant rotası | varsayılan |
|---|---|---|
| `react` | `react` | `anthropic/claude-haiku-5.5` |
| `decision` | `matching.rank` (decision) | `~typesafe/jev-latest` — `None` yapılırsa kural başına LLM |
| `rank` | `matching.rank` | `openai/gpt-oss-20b:nitro` |
| `review` | `review.tools` / `review.message` | `openai/gpt-5.6-terra` |
| `compaction` | `compaction` | `openai/gpt-5.6-terra` |
| `indexing` | `indexing` | `openai/gpt-5.6-terra` |
| `embedding` | `embedding.*` | `openai/text-embedding-3-small` |
| `preamble` | — (Parlant'ta yok, aşağıya bakın) | `openai/gpt-oss-20b:nitro` |

## Parlant'tan bilinçli farklar

- **Preamble fallback**: Parlant'ta preamble yalnızca react modelinin tool çağrısından
  önce kendiliğinden yazdığı metindir; model yazmazsa hiçbir şey gösterilmez.
  Burada `Settings.preamble_fallback=True` (varsayılan) iken model metin yazmadan tool
  çağırırsa `preamble` rotasıyla tek cümle üretilir. Parlant davranışı için `False` yapın.
- Tool skorlaması `fill` ile paralel değil, ilk model çağrısında yapılır (middleware tool
  listesini ancak orada görür). Sorgu embedding'leri kural recall'ından önbellekte olduğu için ek maliyet küçüktür.
- Moderasyon (`moderation.*`), canned response'lar, journey'ler, hook'lar, cost-control ve
  cache ısıtma yok.
- Adım talimatı ayrı bir mesaj yerine sistem mesajının ikinci bloğuna konur.

## Demo

```powershell
.venv/Scripts/python examples/demo.py
```

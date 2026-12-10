"""HTTP routes, one router per area. `app.main` includes them all."""

from . import chat, knowledge, models, phone, projects, scenarios, tools

ROUTERS = [projects.router, models.router, knowledge.router, tools.router, chat.router,
           scenarios.router, phone.router]

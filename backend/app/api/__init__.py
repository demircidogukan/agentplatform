"""HTTP routes, one router per area. `app.main` includes them all."""

from . import chat, knowledge, models, projects, request_log, scenarios, tools

ROUTERS = [projects.router, models.router, knowledge.router, tools.router, chat.router,
           request_log.router, scenarios.router]

"""Role → capabilities (SPEC §3). One rule, read by the MCP server and the agent builder.

A capability names an MCP mount a role may reach. Agents give theirs; `secret_access`
adds `secret`. The MCP server checks each request's token against it; the agent builder
registers only the mounts and delegates it allows, so the model never sees the rest.
"""

from bakers.core.config import Role

# Mount path → the capability a role needs to reach it.
MOUNTS = {"docs": "retrieval", "sales": "sales", "kitchen": "kitchen", "secret": "secret"}


def capabilities(role: Role) -> list[str]:
    # `secret` comes from `secret_access` only, never from an agent that happens to share it.
    caps = [a for a in role.agents if a in MOUNTS.values() and a != "secret"]
    return [*caps, "secret"] if role.secret_access else caps

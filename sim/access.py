"""Room-scoped tokens. Only the test runner and API hold signing credentials."""

import json
import os
from datetime import timedelta
from uuid import uuid4

from livekit import api


def room_access(source: str) -> dict[str, str]:
    room = f"emi-{source}-{uuid4().hex}"
    token = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(f"caller-{uuid4().hex}")
        .with_ttl(timedelta(minutes=2))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                # The scripted simulator sends clock probes over the data channel; browser users
                # (real_user) stay publish-data-blocked.
                can_publish_data=source == "sim",
                can_publish_sources=["microphone"],
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                name=room,
                metadata=json.dumps({"source": source}),
                departure_timeout=5,
                agents=[
                    api.RoomAgentDispatch(agent_name=os.getenv("LIVEKIT_AGENT_NAME", "emi-agent"))
                ],
            )
        )
    )
    return {"url": os.environ["LIVEKIT_URL"], "token": token.to_jwt(), "room": room}

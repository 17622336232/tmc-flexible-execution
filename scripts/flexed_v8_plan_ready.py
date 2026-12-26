"""Check only the already authorised simulation plan. Never call a model here."""
from pathlib import Path


def readiness(store,model):
    status=store.status()
    if not status["signed_in"] or not status["plan_usage_enabled"]:
        return "plan-not-active"
    if model!="gpt-6.1-terra" or not store.is_model_available(model):
        return "model-unavailable"
    if not status["access_token_valid"] and not status["refresh_available"]:
        return "login-needed"
    # Normal project credential lifecycle. Never print, persist, or pass a token onward.
    if not store.get_access_token():
        return "login-needed"
    return "ready" if store.status()["access_token_valid"] else "login-needed"


def check():
    from uav_bridge.chatgpt_auth import CredentialStore,AuthError
    from experiments.task_attack import MODEL
    store=CredentialStore(directory=Path.home()/"uav/Diff-VLA/.runtime/chatgpt")
    try:
        return readiness(store,MODEL)
    except AuthError as error:
        safe={"network_error","invalid_response","refresh_interrupted","not_signed_in","invalid_grant",
              "plan_usage_disabled","refresh_expired","invalid_token","refresh_not_ready","unsafe_storage",
              "invalid_storage","discovery_failed","invalid_jwks","invalid_id_token","jwks_unavailable"}
        return error.code if error.code in safe else "authorization-unavailable"


if __name__=="__main__":
    state=check()
    print("gpt-6.1-terra / medium, subscription only, no inference:",state)
    raise SystemExit(0 if state=="ready" else 1)

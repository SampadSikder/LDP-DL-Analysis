"""Protocol labels used on the command line and in stored configs."""


OLH_PROTOCOLS = {'OLH', 'OLH_User', 'OLH_Server'}


def _resolve_protocol(protocol: str):
    """protocol label -> (base protocol passed to the generator, OLH setting)."""
    if protocol == "OLH_User":
        return "OLH", "user"
    if protocol == "OLH_Server":
        return "OLH", "server"
    return protocol, "server"

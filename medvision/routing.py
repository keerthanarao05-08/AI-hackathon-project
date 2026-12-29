"""Optional validated local image router. Manual confirmation is the default."""
from .adapters import ModelUnavailable, analyze
from .registry import ROOT, SPECIALTIES, evaluation, weights_path


def routing_available(router, root=ROOT):
    if not router or router.get("task") != "classify":
        return False
    mapping = router.get("specialty_map", {})
    return bool(
        router.get("validation_status") == "validated"
        and weights_path(router, root)
        and evaluation(router, root)
        and set(mapping) == set(router.get("classes", []))
        and set(mapping.values()).issubset(SPECIALTIES)
    )


def suggest_specialty(router, image, root=ROOT):
    if not routing_available(router, root):
        raise ModelUnavailable("Validated router not configured")
    result = analyze(router, image, root)
    finding = result["findings"][0]
    return router["specialty_map"][finding["label"]], finding["score"]

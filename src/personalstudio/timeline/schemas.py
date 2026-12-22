"""Generated structural contracts. Python additionally checks project authority and relations."""

from personalstudio.scene.models import SceneGraph

from .edits import Batch, Plan
from .models import Binding, Manifest, Timeline
from .projections import Projection

MODELS = {
    "timeline": Timeline,
    "source-binding": Binding,
    "scene-graph": SceneGraph,
    "revision-manifest": Manifest,
    "edit-batch": Batch,
    "timeline-plan": Plan,
    "delivery-projection": Projection,
}


def schema_documents():
    documents = {}
    for name, model in MODELS.items():
        schema = model.model_json_schema(mode="validation")
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"urn:personalstudio:{name}:1"
        documents[f"{name}.schema.json"] = schema
    return documents

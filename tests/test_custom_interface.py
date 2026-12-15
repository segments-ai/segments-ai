"""Custom-interface datasets: samples and labels are documents in the viewer's own format, sent and read unchanged."""

from typing import Any, Dict, List, Optional

import pydantic
import pytest
from segments import exceptions
from segments.client import SegmentsClient
from segments.resource_api import validate_label_attributes, validate_sample_attributes
from segments.typing import (
    CustomInterfaceAttributes,
    Dataset,
    ImageSampleAttributes,
    ImageVectorLabelAttributes,
    Label,
    Sample,
    TaskAttributes,
    TaskType,
)


SCENE: Dict[str, Any] = {
    "scene": {"id": "scene-1", "taxonomy_version": "v3", "questions_url": "https://example.com/questions.json"},
    "tracks": [{"id": 1, "images": ["crops.bin"]}],
    "assets": {"crops.bin": {"url": "https://bucket.s3.amazonaws.com/crops.bin"}},
}
# Looks like an image vector label, but is a viewer document: its other keys must survive
DOCUMENT: Dict[str, Any] = {
    "annotations": [],
    "tracks": {"1": {"class": "car", "states": [{"from": 0, "to": 12, "doors": "open"}]}},
    "working_state": {"zoom": 2},
}

SAMPLE_FIELDS: Dict[str, Any] = {
    "uuid": "u",
    "name": "scene-1",
    "metadata": {},
    "priority": 0,
    "created_at": "2026-12-15",
    "created_by": "jane",
}


def label_response(label_type: str, attributes: Any) -> Dict[str, Any]:
    return {
        "sample_uuid": "u",
        "label_type": label_type,
        "label_status": "LABELED",
        "labelset": "ground-truth",
        "attributes": attributes,
        "created_at": "2026-12-15",
        "created_by": "jane",
        "updated_at": "2026-12-15",
    }


def dataset_response(task_type: str, task_attributes: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": "scenes",
        "full_name": "jane/scenes",
        "description": "",
        "category": "other",
        "public": False,
        "archived": False,
        "owner": {"username": "jane", "created_at": "2026-12-15"},
        "created_at": "2026-12-15",
        "enable_ratings": False,
        "enable_skip_labeling": True,
        "enable_skip_reviewing": False,
        "enable_save_button": False,
        "enable_label_status_verified": False,
        "enable_same_dimensions_track_constraint": False,
        "enable_3d_region_of_interest": False,
        "enable_interpolation": True,
        "use_timestamps_for_interpolation": True,
        "enable_object_linking": False,
        "task_type": task_type,
        "label_stats": {},
        "metadata": {},
        "task_attributes": task_attributes,
    }


class RecordingClient(SegmentsClient):
    """A client that records the requests it would send instead of sending them."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []

    def _record(self, endpoint: str, data: Any = None, model: Optional[Any] = None, **kwargs: Any) -> Any:
        self.requests.append({"endpoint": endpoint, "data": data})
        return None

    _post = _put = _patch = _record


#############
# Read side #
#############
def test_dataset_with_the_custom_interface_task_type_and_its_viewer_parses() -> None:
    dataset = Dataset.model_validate(
        dataset_response("custom-interface", {"custom_interface": {"url": "https://viewer.example.com/", "v": 2}})
    )

    assert dataset.task_type == TaskType.CUSTOM_INTERFACE
    assert dataset.task_attributes.custom_interface.url == "https://viewer.example.com/"
    assert dataset.task_attributes.model_dump(mode="json", exclude_unset=True) == {
        "custom_interface": {"url": "https://viewer.example.com/", "v": 2}
    }


def test_custom_interface_settings_without_a_url_parse() -> None:
    task_attributes = TaskAttributes.model_validate({"custom_interface": {}})

    assert task_attributes.custom_interface.url is None


def test_custom_interface_sample_keeps_its_document_even_when_it_looks_like_a_segments_sample() -> None:
    document = {"image": {"url": "https://example.com/a.jpg", "crop": [0, 0, 8, 8]}, **SCENE}

    sample = Sample.model_validate({**SAMPLE_FIELDS, "task_type": "custom-interface", "attributes": document})

    assert isinstance(sample.attributes, CustomInterfaceAttributes)
    assert sample.attributes.root == document


def test_sample_of_a_segments_task_type_is_parsed_as_that_type() -> None:
    attributes = {"image": {"url": "https://example.com/a.jpg"}}

    sample = Sample.model_validate({**SAMPLE_FIELDS, "task_type": "vector", "attributes": attributes})

    assert isinstance(sample.attributes, ImageSampleAttributes)


def test_sample_of_a_segments_task_type_refuses_attributes_of_no_segments_type() -> None:
    with pytest.raises(pydantic.ValidationError):
        Sample.model_validate({**SAMPLE_FIELDS, "task_type": "vector", "attributes": SCENE})


def test_sample_of_a_segments_task_type_refuses_a_custom_interface_document() -> None:
    with pytest.raises(pydantic.ValidationError, match="only valid for a custom-interface sample"):
        Sample.model_validate({**SAMPLE_FIELDS, "task_type": "vector", "attributes": CustomInterfaceAttributes(SCENE)})


def test_sample_of_a_task_type_the_sdk_does_not_know_still_parses() -> None:
    attributes = {"image": {"url": "https://example.com/a.jpg"}}

    sample = Sample.model_validate({**SAMPLE_FIELDS, "task_type": "a-future-task-type", "attributes": attributes})

    assert isinstance(sample.attributes, ImageSampleAttributes)


@pytest.mark.parametrize("attributes", [None, {}])
def test_custom_interface_sample_without_a_document_parses(attributes: Any) -> None:
    sample = Sample.model_validate({**SAMPLE_FIELDS, "task_type": "custom-interface", "attributes": attributes})

    assert (sample.attributes.root if attributes is not None else sample.attributes) == attributes


def test_sample_without_a_task_type_matching_no_segments_type_is_kept_as_a_custom_interface_document() -> None:
    sample = Sample.model_validate({**SAMPLE_FIELDS, "attributes": SCENE})

    assert isinstance(sample.attributes, CustomInterfaceAttributes)
    assert sample.attributes.root == SCENE


def test_sample_without_a_task_type_of_a_segments_type_is_parsed_as_that_type() -> None:
    sample = Sample.model_validate({**SAMPLE_FIELDS, "attributes": {"image": {"url": "https://example.com/a.jpg"}}})

    assert isinstance(sample.attributes, ImageSampleAttributes)


def test_sample_without_attributes_parses() -> None:
    assert Sample.model_validate({**SAMPLE_FIELDS, "attributes": None}).attributes is None


def test_sample_attributes_that_are_not_an_object_are_refused() -> None:
    with pytest.raises(pydantic.ValidationError):
        Sample.model_validate({**SAMPLE_FIELDS, "attributes": ["not", "an", "object"]})


def test_custom_interface_sample_dumps_its_document_unchanged() -> None:
    sample = Sample.model_validate({**SAMPLE_FIELDS, "task_type": "custom-interface", "attributes": SCENE})

    assert sample.model_dump(mode="json")["attributes"] == SCENE


def test_custom_interface_label_keeps_its_document_even_when_it_looks_like_a_segments_label() -> None:
    label = Label.model_validate(label_response("custom-interface", DOCUMENT))

    assert isinstance(label.attributes, CustomInterfaceAttributes)
    assert label.attributes.root == DOCUMENT
    assert label.model_dump(mode="json")["attributes"] == DOCUMENT


@pytest.mark.parametrize("attributes", [None, {}])
def test_custom_interface_label_without_a_document_parses(attributes: Any) -> None:
    label = Label.model_validate(label_response("custom-interface", attributes))

    assert (label.attributes.root if attributes is not None else label.attributes) == attributes


def test_segments_label_is_still_parsed_as_its_type() -> None:
    label = Label.model_validate(label_response("vector", {"format_version": "0.1", "annotations": []}))

    assert isinstance(label.attributes, ImageVectorLabelAttributes)


def test_segments_label_with_invalid_attributes_is_still_refused() -> None:
    with pytest.raises(pydantic.ValidationError):
        Label.model_validate(label_response("vector", {**DOCUMENT, "annotations": "not a list"}))


def test_segments_label_refuses_a_custom_interface_document() -> None:
    with pytest.raises(pydantic.ValidationError, match="only valid for a custom-interface label"):
        Label.model_validate(label_response("vector", CustomInterfaceAttributes(DOCUMENT)))


##############
# Write side #
##############
def test_add_sample_sends_a_custom_interface_document_unchanged() -> None:
    client = RecordingClient()

    client.add_sample("jane/scenes", "scene-1", CustomInterfaceAttributes(SCENE))

    assert client.requests[0]["data"]["attributes"] == SCENE


def test_add_samples_sends_custom_interface_documents_unchanged() -> None:
    client = RecordingClient()

    client.add_samples("jane/scenes", [{"name": "scene-1", "attributes": CustomInterfaceAttributes(SCENE)}])

    assert client.requests[0]["data"][0]["attributes"] == SCENE


def test_update_sample_sends_a_custom_interface_document_unchanged() -> None:
    client = RecordingClient()

    client.update_sample("u", attributes=CustomInterfaceAttributes(SCENE))

    assert client.requests[0]["data"]["attributes"] == SCENE


def test_add_label_sends_a_custom_interface_document_unchanged() -> None:
    client = RecordingClient()

    client.add_label("u", "ground-truth", CustomInterfaceAttributes(DOCUMENT))

    assert client.requests[0]["data"]["attributes"] == DOCUMENT


def test_update_label_sends_a_custom_interface_document_unchanged() -> None:
    client = RecordingClient()

    client.update_label("u", "ground-truth", CustomInterfaceAttributes(DOCUMENT))

    assert client.requests[0]["data"]["attributes"] == DOCUMENT


def test_a_label_read_back_can_be_sent_again_unchanged() -> None:
    client = RecordingClient()
    label = Label.model_validate(label_response("custom-interface", DOCUMENT))

    client.update_label("u", "ground-truth", label.attributes)

    assert client.requests[0]["data"]["attributes"] == DOCUMENT


def test_a_label_edited_in_place_is_sent_with_the_edit() -> None:
    client = RecordingClient()
    label = Label.model_validate(label_response("custom-interface", DOCUMENT))

    label.attributes.root["reviewed"] = True
    client.update_label("u", "ground-truth", label.attributes)

    assert client.requests[0]["data"]["attributes"] == {**DOCUMENT, "reviewed": True}


def test_add_sample_still_refuses_an_unwrapped_document_before_sending() -> None:
    client = RecordingClient()

    with pytest.raises(exceptions.ValidationError):
        client.add_sample("jane/scenes", "scene-1", SCENE)

    assert client.requests == []


def test_add_label_still_validates_segments_labels() -> None:
    client = RecordingClient()

    client.add_label("u", "ground-truth", {"format_version": "0.1", "annotations": [], "unknown": 1})

    assert client.requests[0]["data"]["attributes"] == {"format_version": "0.1", "annotations": []}


################
# Resource API #
################
def test_resource_api_takes_plain_dicts_for_a_custom_interface_dataset() -> None:
    sample_attributes = validate_sample_attributes(SCENE, TaskType.CUSTOM_INTERFACE)
    label_attributes = validate_label_attributes(DOCUMENT, TaskType.CUSTOM_INTERFACE)

    assert sample_attributes == CustomInterfaceAttributes(SCENE)
    assert label_attributes == CustomInterfaceAttributes(DOCUMENT)

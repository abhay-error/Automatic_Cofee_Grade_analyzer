from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from web.server import app

client = TestClient(app)
SAMPLES = Path(__file__).resolve().parent.parent / "web" / "samples"


def jpg(path):
    return ("files", (path.name, path.read_bytes(), "image/jpeg"))


def test_health_and_index():
    assert client.get("/api/health").json()["status"] == "ok"
    assert "Bean Grader" in client.get("/").text


def test_model_info_lists_engines():
    assert "classic" in client.get("/api/model").json()["engines"]


def test_rejects_unknown_engine():
    r = client.post("/api/grade", files=[jpg(SAMPLES / "grade_a.jpg")], data={"engine": "nope"})
    assert r.status_code == 400


def test_non_image_is_reported_not_crashed():
    r = client.post("/api/grade", files=[("files", ("x.jpg", b"not an image", "image/jpeg"))], data={"engine": "classic"})
    assert r.status_code == 200 and r.json()["photos"][0]["error"]


def test_blank_photo_reports_no_bean():
    blank = cv2.imencode(".jpg", np.full((300, 400, 3), 230, np.uint8))[1].tobytes()
    r = client.post("/api/grade", files=[("files", ("blank.jpg", blank, "image/jpeg"))], data={"engine": "classic"})
    assert r.json()["photos"][0]["beans"] == [] and r.json()["summary"]["beans"] == 0


def test_classic_engine_grades_sample():
    r = client.post("/api/grade", files=[jpg(SAMPLES / "grade_d.jpg")], data={"engine": "classic"}).json()
    beans = r["photos"][0]["beans"]
    assert len(beans) == 1 and beans[0]["grade"] in "ABCD"
    assert abs(sum(beans[0]["probabilities"].values()) - 1) < 1e-3

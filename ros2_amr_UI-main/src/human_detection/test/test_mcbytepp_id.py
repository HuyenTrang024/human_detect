"""McByte++ (tracking/mcbytepp, không mask): giữ đúng ID khi người ra khỏi khung rồi quay lại.

Cảnh tổng hợp: mỗi người là một khối 3 màu, ReID = histogram màu ("hist"), không cần
YOLO / trọng số / GPU. Phần mask EdgeTAM cần GPU nên không test ở đây (chạy tools/live_mcbytepp_test.py).
"""

import numpy as np

from human_detection.tracking.mcbytepp import McBytePPTracker, ReIDEmbedder

H, W = 360, 640
COLORS = {                      # BGR: áo, quần, giày
    "P": ((0, 0, 220), (200, 80, 0), (30, 30, 30)),
    "Q": ((0, 200, 0), (0, 220, 220), (240, 240, 240)),
}


def person_box(x, y2=300, w=80, h=200):
    return np.array([x, y2 - h, x + w, y2], dtype=float)


def render(people):
    img = np.full((H, W, 3), 128, np.uint8)
    for name, b in people:
        x1, y1, x2, y2 = b.astype(int)
        hh = (y2 - y1) // 3
        for k, c in enumerate(COLORS[name]):
            img[y1 + k * hh:y1 + (k + 1) * hh if k < 2 else y2, x1:x2] = c
    return img


def make(**kw):
    p = dict(embedder=ReIDEmbedder("hist"), cmc_method="none", reid_sim_thresh=0.8, reid_new_max_len=20,
             reid_border_sides="none")
    p.update(kw)
    return McBytePPTracker(**p)


def step(tr, people):
    """people: [(tên, box)]. Trả về {tên: ID xuất ra} của những người tracker đang báo."""
    img = render(people)
    dets = np.array([[*b, 0.9] for _, b in people]).reshape(-1, 5)
    out, _, _ = tr.update(dets, img)
    res = {}
    for t in out:
        x, y, w, h = t.last_det_tlwh
        c = np.array([x + w / 2, y + h / 2])
        name = min(people, key=lambda nb: np.linalg.norm((nb[1][:2] + nb[1][2:]) / 2 - c))[0]
        res[name] = t.output_id
    return res


def walk(tr, name, xs, others=()):
    ids = []
    for x in xs:
        ids.append(step(tr, [(name, person_box(x))] + list(others)).get(name))
    return ids


def test_one_person_keeps_id():
    tr = make()
    ids = walk(tr, "P", range(100, 400, 5))
    assert ids[-1] == 1 and set(i for i in ids[2:] if i is not None) == {1}


def test_leave_long_and_return_elsewhere_gets_same_id():
    """Người ra khỏi khung lâu hơn track_buffer (track bị xoá, vào bộ nhớ) rồi vào lại ở phía bên kia."""
    tr = make()
    walk(tr, "P", range(100, 400, 5))
    for _ in range(60):                           # vắng 60 frame > track_buffer 30
        step(tr, [])
    ids = walk(tr, "P", range(520, 300, -5))
    assert ids[-1] == 1, ids
    assert all(i is None or i == 1 or i < 0 for i in ids)      # chỉ ID tạm (âm) rồi ID 1, không cấp ID mới


def test_leave_short_and_return_elsewhere_gets_same_id():
    """Vắng < track_buffer: track còn ở trạng thái mất dấu. Bản gốc McByte++ cấp ID mới; reid_include_lost sửa."""
    tr = make()
    walk(tr, "P", range(100, 300, 5))
    for _ in range(10):
        step(tr, [])
    ids = walk(tr, "P", range(500, 380, -5))
    assert ids[-1] == 1, ids

    tr = make(reid_include_lost=False)
    walk(tr, "P", range(100, 300, 5))
    for _ in range(10):
        step(tr, [])
    assert walk(tr, "P", range(500, 380, -5))[-1] != 1      # hành vi gốc: ID mới


def test_new_person_gets_new_id():
    """Người khác (màu khác) đi vào khi người cũ đang vắng thì phải nhận ID mới, không lấy ID người cũ."""
    tr = make()
    walk(tr, "P", range(100, 300, 5))
    for _ in range(60):
        step(tr, [])
    ids = walk(tr, "Q", range(500, 300, -5))
    assert ids[-1] == 2, ids


def test_two_people_one_leaves_and_returns():
    tr = make()
    q = ("Q", person_box(450))
    for x in range(100, 250, 5):
        res = step(tr, [("P", person_box(x)), q])
    assert res == {"P": 1, "Q": 2}
    for _ in range(60):
        step(tr, [q])
    ids = walk(tr, "P", range(20, 250, 5), others=[q])
    assert ids[-1] == 1, ids
    assert step(tr, [("P", person_box(250)), q]) == {"P": 1, "Q": 2}


def test_no_reid_finalizes_immediately():
    tr = make(embedder=None)
    ids = walk(tr, "P", range(100, 200, 5))
    assert all(i is None or i > 0 for i in ids) and ids[-1] == 1

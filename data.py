"""生成带标准答案的合成对话记忆任务。"""

import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SIZES = {"sft": 240, "rl": 400, "dev": 80, "test": 120, "ood": 60}
CASES = ("read", "update", "delete", "missing")
NAMES = ("小林", "小周", "小赵", "小王", "小陈", "小刘", "小吴", "小孙")
VALUES = {
    "送餐地址": ("南门", "北门", "东门", "西门", "大厅", "前台", "一号楼", "二号楼"),
    "开会地点": ("甲室", "乙室", "丙室", "丁室", "大厅", "前台", "一楼", "二楼"),
    "默认饮料": ("白水", "牛奶", "豆浆", "红茶", "绿茶", "咖啡", "果汁", "苏打水"),
}

TEMPLATES = {
    "set": ("我的{field}设为{value}。", "请记下，我的{field}是{value}。"),
    "delete": ("删掉我的{field}。", "请把之前保存的{field}清除。"),
    "hypothesis": ("如果{field}改成{value}会更方便吗？", "我在考虑{value}，{field}先别改。"),
}
OOD_TEMPLATES = {
    "set": ("之后按{value}执行，我确认这是最新的{field}。", "以这次为准，{field}用{value}。"),
    "delete": ("{field}这项从记录里撤掉，以后留空。", "之前登记的{field}作废并清除。"),
    "hypothesis": ("{value}只是{field}的备选方案，我还在考虑。", "就{field}而言，我只是假设使用{value}。"),
}


def write_jsonl(path, rows):
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_case(rng, case, split):
    user, other = rng.sample(NAMES, 2)
    field, unrelated, _ = rng.sample(list(VALUES), len(VALUES))
    first, second = rng.sample(VALUES[field], 2)
    targets = []
    if case != "missing":
        targets.append((user, field, "set", first))
    if case == "update":
        targets.append((user, field, "set", second))
    if case == "delete":
        targets.append((user, field, "delete", None))

    distractors = [
        (other, field, "set", second),
        (user, field, "hypothesis", rng.choice(VALUES[field])),
        (user, unrelated, "set", rng.choice(VALUES[unrelated])),
    ]
    for _ in range(rng.randint(5, 8) if split == "ood" else rng.randint(0, 2)):
        name, key = rng.choice(((other, field), (other, unrelated), (user, unrelated)))
        action = rng.choice(("set", "delete", "hypothesis"))
        distractors.append((name, key, action, rng.choice(VALUES[key]) if action != "delete" else None))

    rng.shuffle(distractors)
    events = distractors
    positions = sorted(rng.sample(range(len(events) + len(targets)), len(targets)))
    for position, target in zip(positions, targets, strict=True):
        events.insert(position, target)

    lines = []
    answer, evidence = None, None
    templates = OOD_TEMPLATES if split == "ood" else TEMPLATES
    for index, (name, key, action, value) in enumerate(events, start=1):
        record = f"r{index:02d}"
        message = rng.choice(templates[action]).format(field=key, value=value)
        lines.append(f"[{record}] {name}：{message}")
        if name == user and key == field and action in ("set", "delete"):
            answer, evidence = value, record

    instructions = "按顺序读取对话。只采纳本人确认的设置或删除。输出 JSON 对象，恰好包含 answer 和 evidence。缺少有效值用 null，evidence 填对应记录编号。若从未设置，两个字段都用 null。"
    question = rng.choice((
        f"问：{user}当前的{field}是什么？",
        f"问：现在应该记住{user}的什么{field}？",
    ))
    content = "\n".join([instructions, *lines, question])
    return {
        "prompt": [{"role": "user", "content": content}],
        "answer": answer,
        "evidence": evidence,
        "case_type": case,
        "template_id": "ood" if split == "ood" else "standard",
    }, tuple(events)


def make_data():
    DATA.mkdir(exist_ok=True)
    used_prompts = set()
    used_events = set()
    for split_index, (split, size) in enumerate(SIZES.items()):
        rng = random.Random(42 + split_index)
        rows = []
        for index in range(size):
            while True:
                row, events = build_case(rng, CASES[index % len(CASES)], split)
                content = row["prompt"][0]["content"]
                if content not in used_prompts and events not in used_events:
                    break
            used_prompts.add(content)
            used_events.add(events)
            row["id"] = f"{split}-{index:04d}"
            if split == "sft":
                output = json.dumps(
                    {"answer": row["answer"], "evidence": row["evidence"]}, ensure_ascii=False
                )
                row["completion"] = [{"role": "assistant", "content": output}]
            rows.append(row)
        rng.shuffle(rows)
        write_jsonl(DATA / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)}")


if __name__ == "__main__":
    make_data()

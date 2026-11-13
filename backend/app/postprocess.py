from app.categories import TARGET_IDS
from app.schemas import Draft


def sanitize_drafts(drafts: list[Draft], source_mc: int) -> list[Draft]:
    seen: set[int] = set()
    out: list[Draft] = []
    for d in drafts:
        if d.mcId not in TARGET_IDS:
            continue
        if d.mcId == source_mc:
            continue
        if d.mcId in seen:
            continue
        seen.add(d.mcId)
        title = d.title.strip() if isinstance(d.title, str) and d.title.strip() else None
        text = d.text.strip() if isinstance(d.text, str) and d.text.strip() else None
        out.append(Draft(mcId=d.mcId, title=title, text=text))
    return sorted(out, key=lambda x: x.mcId)

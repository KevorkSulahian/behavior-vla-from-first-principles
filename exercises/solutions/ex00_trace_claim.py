from behavior_course.data.provenance import load_claims


def trace(claim_id: str) -> dict:
    for c in load_claims():
        if c["id"] == claim_id:
            return {"transcript": c["transcript_timestamp"], "paper": c["paper_section"],
                    "permalink": c["permalink"], "status": c["status"]}
    raise KeyError(claim_id)

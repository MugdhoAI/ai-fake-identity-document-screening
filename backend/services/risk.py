def score(validation: dict, tampering: dict, deepfake: dict) -> tuple[int, str, list[str]]:
    score = 5
    reasons = list(validation.get("reasons", []))
    score += 22 * sum(c["status"] == "WARNING" for c in validation.get("checks", []))
    score += 42 * sum(c["status"] == "FAIL" for c in validation.get("checks", []))
    tamper = tampering.get("tamper_probability_estimate", 0)
    score += round(tamper * 35)
    if tamper >= .35: reasons.append("Compression-inconsistency signal is elevated; inspect the heatmap.")
    face = deepfake.get("manipulation_probability_estimate")
    if face is not None: score += round(face * 20)
    if deepfake.get("face_count", 0) > 1: score += 15; reasons.append("Multiple faces were detected; verify the portrait region.")
    score = min(100, score)
    level = "HIGH" if score >= 65 else "MEDIUM" if score >= 30 else "LOW"
    if not reasons: reasons.append("No strong rule-based inconsistency was found; manual review remains required.")
    return score, level, reasons

"""All prompts. The [TAG] first line is only used by the mock backend."""


def answer_prompt(question, instruction, notes, episodes):
    parts = ["[ANSWER]", "You are an agent that answers questions using your memory."]
    if notes:
        parts.append("Memory notes (summaries; they may be incomplete or outdated):")
        parts += [f"- (t={n.t}) {n.text}" for n in notes]
    if episodes:
        parts.append("Past episodes (raw observations, with timestamps):")
        parts += [f"[t={e.t}] {e.text}" for e in episodes]
    if notes and episodes:
        parts.append("If a note conflicts with a more recent episode, trust the episode.")
    if not notes and not episodes:
        parts.append("(Your memory is empty. Give your best guess.)")
    parts += [f"Question: {question}", instruction, "Answer:"]
    return "\n".join(parts)


def consolidation_prompt(batch, related, hint):
    rel = [f"- {n.text}" for n in related] or ["(none)"]
    eps = [f"(id={e.id}) [t={e.t}] {e.text}" for e in batch]
    return "\n".join([
        "[CONSOLIDATE]",
        "You maintain the long-term memory of an agent as a list of short notes.",
        "Existing related notes:", *rel,
        "New episodes:", *eps,
        f"Task: write the notes that should be stored for the new episodes. {hint}",
        "If an existing note covers the same thing, write the updated version of it.",
        "Format: one note per line, exactly: NOTE: <text> | SRC: <episode ids, comma separated>",
        "Write only the notes.",
    ])


def contradict_prompt(a, b):
    return "\n".join([
        "[CONTRADICT]",
        f"Statement 1: {a}",
        f"Statement 2: {b}",
        "Do these two statements give conflicting information about the same thing? Answer YES or NO.",
        "Answer:",
    ])

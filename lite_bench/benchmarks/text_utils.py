"""Text extraction helpers shared by every benchmark verifier.

Responsibility
--------------
Turn free-form model output into ONE comparable token: the contents of a
``\\boxed{...}`` wrapper, a number, or a multiple-choice letter.

Invariants
----------
* Every function here is PURE: no I/O, no dataset access, no randomness, no
  global state. The same input always yields the same output — determinism is
  a core project invariant because a run must be replayable byte-for-byte.
* The helpers are deliberately lenient about *formatting* (dollar signs,
  ``\\mathbf{}`` wrappers, markdown fences, thousand separators, truncated
  boxes are all tolerated) but conservative about *meaning*: when nothing
  unambiguously looks like an answer they return ``None`` rather than guess.
  Returning ``None`` scores 0.0, which is always the safe direction.

Why the regexes look the way they do
------------------------------------
Each pattern below has a comment explaining the failure it prevents. They have
been tightened repeatedly against real false positives, so please read the
comment before "simplifying" one — most of the odd-looking lookarounds exist
to stop a very specific mis-extraction.
"""

from __future__ import annotations

import re
import textwrap

__all__ = [
    "_NEGATION_HINTS",
    "_PRONOUN_I",
    "_candidate_letter_matches",
    "_candidate_letters",
    "_clean_latex",
    "_extract_boxed",
    "_extract_letter",
    "_extract_number",
    "_extract_sci_number",
    "_negation_before",
    "_strip_code_blocks",
]


def _clean_latex(text: str) -> str:
    """Strip cosmetic LaTeX wrappers so the payload can be compared directly.

    Removes ``\\mathbf{}``/``\\mathrm{}``/``\\text{}``-style wrappers,
    ``\\left``/``\\right``/``\\displaystyle`` modifiers and ``$`` signs. Only
    the *outer* formatting goes — a ``\\frac`` body is left untouched because
    it carries meaning.
    """
    if not text:
        return text
    # Strip common LaTeX formatting wrappers: \mathbf{}, \mathrm{}, \text{}, \textbf{}, \mathit{}, etc.
    cleaned = re.sub(
        r"\\(?:mathbf|mathrm|text|textbf|mathit|mathsf|mathtt)\{([^{}]+)\}", r"\1", text
    )
    cleaned = re.sub(r"\\(?:left|right|displaystyle)", "", cleaned)
    cleaned = cleaned.replace("$", "").strip()
    return cleaned


def _strip_code_blocks(text: str) -> str:
    """Return the model's code, without prose or markdown fences.

    When several fenced blocks exist, prefer one that actually contains a
    definition or an assertion; otherwise take the longest. This matters
    because models often emit a short "here's the idea" snippet before the
    real solution.
    """
    text = textwrap.dedent(text).strip()
    matches = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    if matches:
        with_def = [m for m in matches if "def " in m or "class " in m or "assert" in m]
        if with_def:
            return textwrap.dedent(with_def[0]).strip()
        return textwrap.dedent(max(matches, key=len)).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python|py)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    return textwrap.dedent(text).strip()


def _extract_boxed(text: str) -> str | None:
    """Return the contents of the LAST ``\\boxed{...}`` in ``text``.

    Models frequently change their mind mid-answer, so the last box wins. The
    brace walk (rather than a regex) is what allows nested braces such as
    ``\\boxed{\\frac{x^2}{y+1}}``, and it also tolerates a *truncated* final
    box (``\\boxed{123``) — a response cut off by the token limit would
    otherwise score 0 despite being correct.
    """
    idx = text.rfind(r"\boxed")
    if idx != -1:
        # Tolerate optional whitespace between \boxed and the opening brace
        # (\boxed{42} and \boxed {42}).
        brace = text.find("{", idx + len(r"\boxed"))
        if brace != -1:
            substr = text[brace + 1 :]
            open_braces = 1
            chars = []
            for c in substr:
                if c == "{":
                    open_braces += 1
                elif c == "}":
                    open_braces -= 1
                    if open_braces == 0:
                        break
                chars.append(c)
            # Support completed or truncated boxed sequences
            if chars:
                return _clean_latex("".join(chars).strip())

    m = re.findall(r"\\boxed\s*\{([^{}]+)\}", text)
    if m:
        return _clean_latex(m[-1].strip())
    return None


def _extract_sci_number(text: str) -> str | None:
    """Parse a scientific-notation number the plain regex would mangle.

    Handles both programmer notation (``4.4e-9``, ``5.07E+1``) and the LaTeX
    form models favour for physics answers (``4.4 \\times 10^{-9}``,
    ``2.5 \\cdot 10^{3}``). Returns the value as a plain decimal string so
    callers can ``float()`` it directly, or ``None`` if nothing matches. This
    closes a factual hole: the plain number regex would pull just the exponent
    out of ``\\boxed{4.4 \\times 10^{-9}}`` and score the answer wrong.
    """
    m = re.search(
        r"(-?(?:\d+(?:\.\d+)?|\.\d+))\s*[eE]\s*([+-]?\d+)",
        text,
    )
    if m:
        try:
            return repr(float(f"{m.group(1)}e{m.group(2)}"))
        except ValueError:
            return None
    m = re.search(
        r"(-?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:\\times|\\cdot|\*|×)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        text,
    )
    if m:
        try:
            # Build the same e-notation string as the programmer form so both
            # paths share one float round-trip (no mantissa*power artefacts).
            return repr(float(f"{m.group(1)}e{m.group(2)}"))
        except (ValueError, OverflowError):
            return None
    return None


def _extract_number(text: str) -> str | None:
    """Extract the final numeric answer from ``text``, or ``None``.

    Precedence: an explicit GSM8K ``#### n`` marker, then a boxed literal,
    then scientific notation, then the last free-standing number.
    """
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()

    boxed = _extract_boxed(text)
    if boxed:
        cleaned_boxed = _clean_latex(boxed)
        m_boxed = re.search(r"^-?[\d,]+(?:\.\d+)?$", cleaned_boxed.replace(",", "").strip())
        if m_boxed:
            return m_boxed.group(0)

    # Avoid extracting isolated digits from LaTeX fractions like \frac{3}{5}, \dfrac{3}{5}, \tfrac{3}{5}
    cleaned = re.sub(r"\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}", "", text)
    cleaned = _clean_latex(cleaned)

    # Scientific notation must take priority over the plain-number scan: the
    # plain regex would otherwise grab the exponent digits of "4.4e-09" (-> "9")
    # or the base of a "\times 10^n" form. This matters for both SciBench golds
    # (floats rendered as 4.4e-09) and model answers. Only fires when an actual
    # mantissa+exponent pair is present, so plain-number cases are unaffected.
    sci = _extract_sci_number(boxed) if boxed else None
    if sci is None:
        sci = _extract_sci_number(cleaned)
    if sci is not None:
        return sci

    # The lookahead deliberately allows a trailing sentence period ("...is 42.")
    # while the lookbehind still stops us splitting decimals like 3.14.
    nums = re.findall(r"(?<![\d\w.-])-?[\d,]+(?:\.\d+)?(?![\d\w-])", cleaned)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


# Matches the English pronoun "I" when followed by a lowercase word
# ("I think", "I believe", ...), which is nearly never an option letter.
_PRONOUN_I = re.compile(r"\bI\b(?=\s+[a-z])")

# Negation words that invalidate an option letter stated right after them.
_NEGATION_HINTS = re.compile(r"\b(?:not|isn't|is not|except)\b", re.IGNORECASE)


def _negation_before(text: str, pos: int, window: int = 40) -> bool:
    """True when a negation word sits within ~``window`` chars before ``pos``.

    The window is cut at clause boundaries (.,;:!? and newlines) so a negated
    earlier clause does not leak into a later one: "It is not A, it is B" keeps
    B, while "The answer is not C" rejects C.
    """
    prefix = text[max(0, pos - window) : pos]
    cut = max(prefix.rfind(c) for c in ".,;:!?\n")
    if cut != -1:
        prefix = prefix[cut + 1 :]
    return bool(_NEGATION_HINTS.search(prefix))


def _candidate_letter_matches(text: str) -> list[tuple[str, int]]:
    """Single-letter option candidates as (token, start), minus prose false
    positives: the article "a"/"i" (always lowercase) and the pronoun "I"
    ("I think")."""
    out: list[tuple[str, int]] = []
    cleaned_text = _clean_latex(text)
    for m in re.finditer(r"\b([A-Ja-j])\b", cleaned_text):
        tok = m.group(1)
        if tok in ("a", "i"):
            continue
        if tok == "I" and _PRONOUN_I.match(cleaned_text, m.start()):
            continue
        out.append((tok, m.start()))
    return out


def _candidate_letters(text: str) -> list[str]:
    """Just the letters from :func:`_candidate_letter_matches`, positions dropped."""
    return [tok for tok, _ in _candidate_letter_matches(text)]


def _extract_letter(response: str, valid: set[str] | None = None) -> str | None:
    """Extract the chosen option letter (A-J) from a multiple-choice response.

    Scoring contract
    ----------------
    Returns the model's final answer letter, or ``None`` when it cannot be
    determined. Callers compare the result to the gold letter for exact
    equality; there is no partial credit.

    The tiers run strongest-signal-first: an explicit ``\\boxed{X}``, then an
    "answer is X" clause, then a standalone letter line, then weaker patterns,
    then a reverse scan of the last line and finally the whole response. Each
    tier is checked right-to-left (later mentions win — models restate their
    conclusion at the end) and every candidate is rejected if a negation sits
    in the same clause.
    """
    if valid is None:
        valid = {"A", "B", "C", "D"}
    valid_upper = {v.upper() for v in valid}

    boxed = _extract_boxed(response)
    if boxed:
        cleaned_boxed = _clean_latex(boxed).strip().upper()
        if cleaned_boxed in valid_upper:
            return cleaned_boxed
        cands_boxed = _candidate_letters(cleaned_boxed)
        if cands_boxed and cands_boxed[-1].upper() in valid_upper:
            return cands_boxed[-1].upper()

    # (?![A-Za-z]) anchors the captured letter so the first word of a longer
    # token ("indeed", "is") can never be read as an option letter.
    strong = list(
        re.finditer(
            r"(?:answer|choice)\s*(?:is|:)\s*\(?([A-Ja-j])\)?(?![A-Za-z])",
            response,
            flags=re.IGNORECASE,
        )
    )
    for m in reversed(strong):
        letter = m.group(1).upper()
        if letter in valid_upper and not _negation_before(response, m.start(1)):
            return letter

    lines = [ln for ln in response.strip().splitlines() if ln.strip()]

    standalone = None
    for ln in lines:
        cleaned_ln = _clean_latex(ln)
        m = re.fullmatch(r"\s*\(?([A-Ja-j])\)?[.\):]?\s*", cleaned_ln)
        if m and m.group(1).upper() in valid_upper:
            standalone = m.group(1).upper()
    if standalone:
        return standalone

    weak = list(
        re.finditer(
            r"(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-Ja-j])\)?(?![A-Za-z])",
            response,
            flags=re.IGNORECASE,
        )
    )
    for m in reversed(weak):
        letter = m.group(1).upper()
        if letter == "I":
            continue  # pronoun ("... answer is I think ...") — never a weak match
        if letter in valid_upper and not _negation_before(response, m.start(1)):
            return letter

    if lines:
        cleaned_last = _clean_latex(lines[-1])
        for tok, pos in reversed(_candidate_letter_matches(cleaned_last)):
            letter = tok.upper()
            if letter in valid_upper and not _negation_before(cleaned_last, pos):
                return letter

    cleaned_full = _clean_latex(response)
    for tok, pos in reversed(_candidate_letter_matches(cleaned_full)):
        letter = tok.upper()
        if letter in valid_upper and not _negation_before(cleaned_full, pos):
            return letter

    return None

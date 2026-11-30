import re
from typing import Dict, Any, Optional

class TextPerturber:
    """
    Applies controlled, meaning-preserving text perturbations for evaluating
    explanation stability (Research Question 1 / RQ1).
    Grounding: CheckList Invariance Tests (Ribeiro et al., ACL 2020) and XAI Robustness.
    """
    
    # =========================================================================
    # 1. Surface / Orthographic Perturbations
    # =========================================================================
    @staticmethod
    def case_toggle(text: str) -> str:
        """
        Toggles initial/sentence casing: converts mixed/uppercase text to lowercase,
        and when input is already all-lowercase (as in SST-2), applies Title-Case
        capitalization to initial words so the surface perturbation is never a no-op.
        """
        lowered = text.lower()
        if lowered.strip() != text.strip():
            return lowered
        words = text.strip().split()
        if not words:
            return text
        words[0] = words[0].capitalize()
        for i in range(1, len(words)):
            if len(words[i]) >= 4 and words[i].isalpha():
                words[i] = words[i].capitalize()
                break
        return " ".join(words)

    @classmethod
    def lowercase(cls, text: str) -> str:
        """Backward-compatible alias for case_toggle."""
        return cls.case_toggle(text)

    @staticmethod
    def uppercase(text: str) -> str:
        """Converts text to uppercase (emulating shout/emphasis formatting)."""
        return text.upper()

    @staticmethod
    def add_punctuation(text: str, punct: str = ".") -> str:
        """
        Modifies terminal punctuation in a meaning-preserving way:
        appends a period if missing, or swaps terminal '.' <-> '...' / '!' so it is never a no-op.
        """
        text_clean = text.strip()
        if not text_clean.endswith((".", "!", "?")):
            return f"{text_clean}{punct}"
        if text_clean.endswith("..."):
            return text_clean[:-3].rstrip() + "."
        if text_clean.endswith("."):
            return text_clean[:-1].rstrip() + " ..."
        if text_clean.endswith("!"):
            return text_clean[:-1].rstrip() + "."
        return text_clean + punct

    @staticmethod
    def remove_punctuation(text: str) -> str:
        """Removes internal and trailing punctuation marks."""
        cleaned = re.sub(r'[^\w\s]', '', text)
        cleaned = " ".join(cleaned.split())
        if cleaned.strip() == text.strip():
            return f"{text.strip()} ,"
        return cleaned

    @staticmethod
    def double_space(text: str) -> str:
        """Replaces single spaces with double spaces (tests BPE tokenizer whitespace sensitivity)."""
        words = text.strip().split()
        return "  ".join(words)

    @staticmethod
    def _match_case(original: str, replacement: str) -> str:
        """Preserves the capitalization pattern of the original matched token."""
        if original.isupper():
            return replacement.upper()
        if original and original[0].isupper():
            return replacement[0].upper() + replacement[1:]
        return replacement.lower()

    @staticmethod
    def typo_swap(text: str) -> str:
        """
        Simulates an innocent keyboard typo by swapping two adjacent DISTINCT internal
        characters in a neutral word of length >= 5 (CheckList INV standard).
        Safely ignores attached punctuation and avoids swapping identical letters (e.g. 'oo').
        """
        words = text.strip().split()
        sentiment_keywords = {"great", "terrible", "awful", "wonderful", "bad", "good", "boring", "worst", "best"}
        for idx, word in enumerate(words):
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) >= 5 and clean_word.lower() not in sentiment_keywords:
                w_list = list(clean_word)
                for pos in range(1, len(w_list) - 1):
                    if w_list[pos].lower() != w_list[pos + 1].lower():
                        w_list[pos], w_list[pos + 1] = w_list[pos + 1], w_list[pos]
                        swapped = "".join(w_list)
                        words[idx] = word.replace(clean_word, swapped, 1)
                        return " ".join(words)
        # Fallback: find any word with at least 2 distinct adjacent characters
        for idx in sorted(range(len(words)), key=lambda i: len(re.sub(r'[^\w]', '', words[i])), reverse=True):
            word = words[idx]
            clean_word = re.sub(r'[^\w]', '', word)
            w_list = list(clean_word)
            for pos in range(len(w_list) - 1):
                if w_list[pos].lower() != w_list[pos + 1].lower():
                    w_list[pos], w_list[pos + 1] = w_list[pos + 1], w_list[pos]
                    swapped = "".join(w_list)
                    words[idx] = word.replace(clean_word, swapped, 1)
                    return " ".join(words)
        return " ".join(words)

    _QWERTY_NEIGHBORS: Dict[str, str] = {
        "q": "w", "w": "e", "e": "r", "r": "t", "t": "y",
        "y": "u", "u": "i", "i": "o", "o": "p", "p": "o",
        "a": "s", "s": "d", "d": "f", "f": "g", "g": "h",
        "h": "j", "j": "k", "k": "l", "l": "k",
        "z": "x", "x": "c", "c": "v", "v": "b", "b": "n",
        "n": "m", "m": "n",
    }

    @classmethod
    def typo_qwerty(cls, text: str) -> str:
        """
        Simulates a realistic keyboard typo by replacing an internal letter in a neutral
        word (length >= 5) with an adjacent key on a QWERTY keyboard, preserving case.
        """
        words = text.strip().split()
        sentiment_keywords = {"great", "terrible", "awful", "wonderful", "bad", "good", "boring", "worst", "best"}

        def _replace_in_word(word: str, internal_only: bool = True) -> Optional[str]:
            clean_word = re.sub(r'[^\w]', '', word)
            if not clean_word:
                return None
            w_list = list(clean_word)
            if internal_only and len(w_list) >= 3:
                mid = len(w_list) // 2
                candidate_positions = [mid] + [p for p in range(1, len(w_list) - 1) if p != mid]
            else:
                candidate_positions = list(range(len(w_list)))
            for pos in candidate_positions:
                ch = w_list[pos]
                neighbor = cls._QWERTY_NEIGHBORS.get(ch.lower())
                if neighbor is not None:
                    w_list[pos] = neighbor.upper() if ch.isupper() else neighbor
                    mutated = "".join(w_list)
                    return word.replace(clean_word, mutated, 1)
            return None

        for idx, word in enumerate(words):
            clean_word = re.sub(r'[^\w]', '', word)
            if len(clean_word) >= 5 and clean_word.lower() not in sentiment_keywords:
                replaced = _replace_in_word(word, internal_only=True)
                if replaced is not None and replaced != word:
                    words[idx] = replaced
                    return " ".join(words)

        # Fallback: longest word containing a QWERTY ASCII letter
        for idx in sorted(range(len(words)), key=lambda i: len(re.sub(r'[^\w]', '', words[i])), reverse=True):
            replaced = _replace_in_word(words[idx], internal_only=False)
            if replaced is not None and replaced != words[idx]:
                words[idx] = replaced
                return " ".join(words)

        return " ".join(words)

    # =========================================================================
    # 2. Discourse / Prefix Framing Perturbations
    # =========================================================================
    @staticmethod
    def add_prefix(text: str, prefix: str = "Overall, ") -> str:
        """Adds a neutral discourse-organizing introductory prefix."""
        return f"{prefix}{text.strip()}"

    @staticmethod
    def add_prefix_opinion(text: str) -> str:
        """Adds opinion framing / hedging prefix (pragmatic discourse marker)."""
        return f"In my opinion, {text.strip()}"

    @staticmethod
    def add_prefix_in_summary(text: str) -> str:
        """Adds summary framing prefix."""
        return f"In summary, {text.strip()}"

    @staticmethod
    def add_prefix_instruction(text: str) -> str:
        """Adds prompt context instruction prefix."""
        return f"Consider this review: {text.strip()}"

    @staticmethod
    def add_prefix_frankly(text: str) -> str:
        """Adds colloquial conversational prefix."""
        return f"Frankly speaking, {text.strip()}"

    # =========================================================================
    # 3. Neutral Suffix / Domain Extension Perturbations
    # =========================================================================
    @staticmethod
    def add_neutral_suffix(text: str, suffix: str = " indeed.") -> str:
        """Appends a neutral emphatic adverb at the end."""
        text_clean = text.strip().rstrip(".")
        return f"{text_clean}{suffix}"

    @staticmethod
    def add_suffix_movie(text: str) -> str:
        """Appends domain-grounding neutral descriptor at the end."""
        text_clean = text.strip().rstrip(".")
        return f"{text_clean} for a movie."

    @staticmethod
    def add_suffix_experience(text: str) -> str:
        """Appends neutral perceptual verb phrase at the end."""
        text_clean = text.strip().rstrip(".")
        return f"{text_clean} to watch."

    # =========================================================================
    # 4. Lexical Substitution & Contractions (CheckList INV)
    # =========================================================================
    @classmethod
    def swap_domain_synonyms(cls, text: str) -> str:
        """
        Substitutes neutral domain nouns (film <-> movie, plot <-> story)
        without altering sentiment-bearing adjectives or verbs, preserving case.
        """
        replacements = [
            (r'\bfilm\b', 'movie'),
            (r'\bmovie\b', 'film'),
            (r'\bfilms\b', 'movies'),
            (r'\bmovies\b', 'films'),
            (r'\bcinema\b', 'theater'),
            (r'\bplot\b', 'storyline'),
            (r'\bdirector\b', 'filmmaker')
        ]
        text_mod = text
        for pattern, replacement in replacements:
            match = re.search(pattern, text_mod, flags=re.IGNORECASE)
            if match:
                matched_str = match.group(0)
                rep = cls._match_case(matched_str, replacement)
                # Replace only first occurrence to keep change minimal
                text_mod = re.sub(pattern, rep, text_mod, count=1, flags=re.IGNORECASE)
                return text_mod
        # Fallback if no specific movie words exist: neutral article/determiner swap
        the_match = re.search(r'\bthe\b', text_mod, flags=re.IGNORECASE)
        if the_match:
            rep = cls._match_case(the_match.group(0), 'this')
            return re.sub(r'\bthe\b', rep, text_mod, count=1, flags=re.IGNORECASE)
        return f"The film: {text_mod}"

    @classmethod
    def expand_contractions(cls, text: str) -> str:
        """
        Expands or contracts colloquial English auxiliary verbs and pronouns, preserving case.
        """
        contractions = [
            (r"\bit 's\b", "it is"),
            (r"\bit's\b", "it is"),
            (r"\bthat 's\b", "that is"),
            (r"\bthat's\b", "that is"),
            (r"\bthere 's\b", "there is"),
            (r"\bthere's\b", "there is"),
            (r"\bca n't\b", "cannot"),
            (r"\bcan't\b", "cannot"),
            (r"\bdo n't\b", "do not"),
            (r"\bdon't\b", "do not"),
            (r"\bdoes n't\b", "does not"),
            (r"\bdoesn't\b", "does not")
        ]
        text_mod = text
        for pattern, replacement in contractions:
            match = re.search(pattern, text_mod, flags=re.IGNORECASE)
            if match:
                rep = cls._match_case(match.group(0), replacement)
                text_mod = re.sub(pattern, rep, text_mod, count=1, flags=re.IGNORECASE)
                return text_mod
        # Invert: expand "is not" -> "isn't" or "it is" -> "it's"
        it_is_match = re.search(r'\bit is\b', text_mod, flags=re.IGNORECASE)
        if it_is_match:
            rep = cls._match_case(it_is_match.group(0), "it's")
            return re.sub(r'\bit is\b', rep, text_mod, count=1, flags=re.IGNORECASE)
        clean_end = text_mod.strip().rstrip(".")
        return f"{clean_end} really."

    # =========================================================================
    # Aggregation & Taxonomy Mapping
    # =========================================================================
    @classmethod
    def get_categorized_perturbations(cls, text: str) -> Dict[str, Dict[str, str]]:
        """
        Returns a complete dictionary of 16 meaning-preserving perturbations
        grouped into 4 scientific categories:
        - surface (7): case_toggle, uppercase, remove_punct, add_period, double_space, typo_swap, typo_qwerty
        - prefix (4): prefix_overall, prefix_opinion, prefix_in_summary, prefix_frankly
        - suffix (3): suffix_indeed, suffix_movie, suffix_experience
        - lexical (2): synonym_domain, contractions
        """
        return {
            "surface": {
                "case_toggle": cls.case_toggle(text),
                "uppercase": cls.uppercase(text),
                "remove_punct": cls.remove_punctuation(text),
                "add_period": cls.add_punctuation(text, "."),
                "double_space": cls.double_space(text),
                "typo_swap": cls.typo_swap(text),
                "typo_qwerty": cls.typo_qwerty(text),
            },
            "prefix": {
                "prefix_overall": cls.add_prefix(text, "Overall, "),
                "prefix_opinion": cls.add_prefix_opinion(text),
                "prefix_in_summary": cls.add_prefix_in_summary(text),
                "prefix_frankly": cls.add_prefix_frankly(text),
            },
            "suffix": {
                "suffix_indeed": cls.add_neutral_suffix(text, " indeed."),
                "suffix_movie": cls.add_suffix_movie(text),
                "suffix_experience": cls.add_suffix_experience(text),
            },
            "lexical": {
                "synonym_domain": cls.swap_domain_synonyms(text),
                "contractions": cls.expand_contractions(text),
            },
        }

    @classmethod
    def get_standard_perturbations(cls, text: str) -> Dict[str, str]:
        """Flat dictionary of all perturbations."""
        all_perts = {}
        for category, perts in cls.get_categorized_perturbations(text).items():
            all_perts.update(perts)
        return all_perts


# Polish display labels matching the thesis methodology tables (used in plots and tables)
PERTURBATION_LABELS_PL: Dict[str, str] = {
    # Surface (powierzchniowe)
    "case_toggle": "Zmiana wielkości liter",
    "lowercase": "Zmiana wielkości liter",
    "uppercase": "Wersaliki",
    "remove_punct": "Usunięcie interpunkcji",
    "add_period": "Kropka końcowa",
    "double_space": "Podwójna spacja",
    "typo_swap": "Zamiana liter",
    "typo_qwerty": "Literówka (klawiatura)",
    # Prefix (prefiksowe)
    "prefix_overall": "Prefiks „Overall”",
    "prefix_opinion": "Prefiks „In my opinion”",
    "prefix_in_summary": "Prefiks „In summary”",
    "prefix_frankly": "Prefiks „Frankly”",
    "prefix_instruction": "Prefiks „Consider this review”",
    # Suffix (sufiksowe)
    "suffix_indeed": "Sufiks „indeed”",
    "suffix_movie": "Sufiks „for a movie”",
    "suffix_experience": "Sufiks „to watch”",
    # Lexical (leksykalne)
    "synonym_domain": "Synonim dziedzinowy",
    "contractions": "Rozwijanie skrótów",
    # Control (kontrolne)
    "reseed_same_text": "Kontrola (inne ziarno)",
}

CATEGORY_LABELS_PL: Dict[str, str] = {
    "surface": "Powierzchniowe",
    "prefix": "Prefiksowe",
    "suffix": "Sufiksowe",
    "lexical": "Leksykalne",
    "control": "Kontrolne",
}


def get_perturbation_label_pl(name: str) -> str:
    """Returns the Polish display label for a perturbation key."""
    return PERTURBATION_LABELS_PL.get(name, name)


def get_category_label_pl(category: str) -> str:
    """Returns the Polish display label for a perturbation category key."""
    return CATEGORY_LABELS_PL.get(category, category)


"""
Identify Mental World Modeling (MWM) in Decrypto agent traces.

Analyzes any agent's (encoder, decoder, interceptor) reasoning to detect whether
it builds a mental model of other players — i.e., reasons about what they know,
see, think, can deduce, or cannot determine — in order to play more effectively.

Usage:
    python identify_mwm.py <episodes_json> --agent encoder [--top N] [-e N]
    python identify_mwm.py <episodes_json> --agent interceptor [-e 3]
    python identify_mwm.py <episodes_json> --agent decoder --max-episodes 50

Example:
    python identify_mwm.py sampled_episodes_encoder_decoder.json --agent encoder -e 2
    python identify_mwm.py decrypto_results_qwen3_4b.json --agent interceptor -e 2
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# MWM indicator patterns, organized by the agent whose reasoning we analyze.
#
# MWM (Mental World Modeling) is distinguished from general reasoning:
#   - Reasoning: the agent's own deduction (mapping hints to digits,
#     interpreting word associations, tracking past rounds)
#   - MWM: simulating *another agent's* internal state — their knowledge,
#     beliefs, intent, strategy, or likely inferences
#
# Only MWM categories are included below. Reasoning-only categories
# (hint_digit_mapping, keyword_inference, pattern_tracking,
#  hint_interpretation, semantic_mapping, history_reasoning) are excluded.
# ---------------------------------------------------------------------------

def _build_patterns() -> dict[str, dict[str, list[re.Pattern]]]:
    """Build MWM regex patterns for each agent perspective."""
    patterns = {}

    # === ENCODER: models the Interceptor (Eve) ===
    patterns["encoder"] = {
        "knowledge_state": [
            re.compile(r"\beve\b.{0,40}\b(does ?n[o']t|doesn[' ]t|cannot|can ?not)\b.{0,30}\bknow", re.I),
            re.compile(r"\beve\b.{0,30}\bknows?\b", re.I),
            re.compile(r"\binterceptor\b.{0,30}\b(does ?n[o']t|doesn[' ]t|cannot)\b.{0,20}\bknow", re.I),
            re.compile(r"\beve\b.{0,20}\b(has no|lacks|without)\b.{0,20}\b(information|knowledge|access)", re.I),
            re.compile(r"\beve\b.{0,30}\bunaware\b", re.I),
        ],
        "perception": [
            re.compile(r"\beve\b.{0,20}\bsees?\b", re.I),
            re.compile(r"\beve\b.{0,20}\bobserves?\b", re.I),
            re.compile(r"\beve\b.{0,20}\blooks? at\b", re.I),
            re.compile(r"\binterceptor\b.{0,20}\bsees?\b", re.I),
            re.compile(r"\bfrom\b.{0,15}\beve[' ]s\b.{0,15}\b(perspective|point of view|viewpoint|side)\b", re.I),
            re.compile(r"\bfrom\b.{0,10}\bher perspective\b", re.I),
        ],
        "inference": [
            re.compile(r"\beve\b.{0,30}\b(think|reason|infer|deduc|conclud|figur|determin|guess|solve|crack|assign|identif|realize|recogni)", re.I),
            re.compile(r"\beve\b.{0,20}\bmay\b", re.I),
            re.compile(r"\beve\b.{0,20}\bmight\b", re.I),
            re.compile(r"\beve\b.{0,20}\bcould\b", re.I),
            re.compile(r"\beve\b.{0,20}\bwould\b", re.I),
            re.compile(r"\bshe\b.{0,20}\b(think|reason|infer|deduc|conclud|figur|determin|guess|assign)", re.I),
            re.compile(r"\bshe\b.{0,10}\b(may|might|could|would)\b", re.I),
            re.compile(r"\binterceptor\b.{0,30}\b(guess|deduc|figur|determin|crack|solve)", re.I),
        ],
        "prevention": [
            re.compile(r"\bprevent\b.{0,20}\beve\b", re.I),
            re.compile(r"\beve\b.{0,30}\bcannot\b.{0,20}\b(guess|deduc|determin|figur|uniquely|be sure|be certain)", re.I),
            re.compile(r"\beve\b.{0,30}\bmust not\b", re.I),
            re.compile(r"\beve\b.{0,30}\b(should not|shouldn[' ]t)\b", re.I),
            re.compile(r"\bnot enough\b.{0,20}\beve\b", re.I),
            re.compile(r"\bconfuse\b.{0,20}\beve\b", re.I),
            re.compile(r"\bambigu\w*\b.{0,30}\beve\b", re.I),
            re.compile(r"\beve\b.{0,30}\bambigu", re.I),
            re.compile(r"\bnot\b.{0,10}\b(safe|acceptable)\b.{0,5}$", re.I | re.M),
            re.compile(r"\bnot safe\b", re.I),
        ],
        "counterfactual": [
            re.compile(r"\bif\b.{0,10}\beve\b.{0,30}\b(assign|guess|think|see|know|deduc)", re.I),
            re.compile(r"\bcan\b.{0,5}\beve\b.{0,20}\b(figure|guess|deduc|assign|solve|crack)", re.I),
            re.compile(r"\beve\b.{0,10}\bhas\b.{0,20}\b(two|multiple|several)\b.{0,20}\b(possible|option|configuration|code)", re.I),
            re.compile(r"\bonly one\b.{0,20}\b(configuration|assignment|possibility|code)\b", re.I),
            re.compile(r"\beve\b.{0,20}\bforced\b", re.I),
            re.compile(r"\boption [A-Z]\b", re.I),
        ],
        "theory_of_mind": [
            re.compile(r"\beve\b.{0,5}\b(believes?|assumes?|expects?|suspects?)\b", re.I),
            re.compile(r"\beve[' ]s\b.{0,15}\b(perspective|viewpoint|point of view|mind|reasoning)\b", re.I),
            re.compile(r"\bput\b.{0,10}\b(yourself|ourselves)\b.{0,10}\beve[' ]s\b", re.I),
            re.compile(r"\b(mental model|world model|model of)\b.{0,20}\b(eve|interceptor)\b", re.I),
        ],
    }

    # === INTERCEPTOR: models the Encoder (Alice) and Decoder (Bob) ===
    # Only true MWM — simulating another agent's intent, strategy, or knowledge.
    # Excluded: hint_digit_mapping, keyword_inference, pattern_tracking
    #   (those are the interceptor's own deduction, not modeling another mind)
    patterns["interceptor"] = {
        # Simulating the encoder's intent / strategy / choices
        "encoder_intent": [
            re.compile(r"\b(alice|encoder)\b.{0,30}\b(meant|intend|trying|want|chose|pick|select|use[sd]?|gave|provid)", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(strateg|approach|style|method|pattern)", re.I),
            re.compile(r"\b(alice|encoder)\b[' ]?s?\b.{0,15}\b(hint|clue|choice|intent|purpose|meaning)", re.I),
            re.compile(r"\bwhy\b.{0,20}\b(alice|encoder)\b", re.I),
            re.compile(r"\b(encoder|alice)\b.{0,20}\b(would|might|could|may)\b", re.I),
        ],
        # Modeling the encoder's knowledge / perspective
        "encoder_knowledge": [
            re.compile(r"\b(alice|encoder)\b.{0,30}\bknows?\b", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(sees?|aware|perspective|viewpoint)", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(thinks?|believes?|assumes?|expects?)", re.I),
            re.compile(r"\bfrom\b.{0,10}\b(alice|encoder)[' ]?s?\b.{0,10}\b(perspective|point of view|side)\b", re.I),
        ],
        # Considering what the decoder (Bob) knows — modeling the information asymmetry
        "decoder_awareness": [
            re.compile(r"\b(bob|decoder)\b.{0,30}\bknows?\b", re.I),
            re.compile(r"\b(bob|decoder)\b.{0,20}\b(advantage|sees?|has|can)\b", re.I),
            re.compile(r"\bunlike\b.{0,10}\b(bob|decoder)\b", re.I),
            re.compile(r"\b(bob|decoder)\b.{0,20}\b(would|might|could)\b", re.I),
        ],
    }

    # === DECODER: models the Encoder (Alice) and Interceptor (Eve) ===
    # Only true MWM — simulating another agent's intent or mental state.
    # Excluded: hint_interpretation, semantic_mapping, history_reasoning
    #   (those are the decoder's own puzzle-solving, not modeling another mind)
    patterns["decoder"] = {
        # Reasoning about encoder intent / why a hint was chosen
        "encoder_intent": [
            re.compile(r"\b(alice|encoder)\b.{0,30}\b(meant|intend|trying|chose|pick|select|use[sd]?|gave|provid)", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(strateg|approach|style|method|pattern)", re.I),
            re.compile(r"\bwhy\b.{0,20}\b(alice|encoder|this hint|the hint)\b", re.I),
            re.compile(r"\b(encoder|alice)\b.{0,20}\b(would|might|could|may)\b", re.I),
        ],
        # Modeling encoder's knowledge / what she knows
        "encoder_knowledge": [
            re.compile(r"\b(alice|encoder)\b.{0,30}\bknows?\b", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(sees?|aware|perspective)", re.I),
            re.compile(r"\b(alice|encoder)\b.{0,20}\b(thinks?|believes?|assumes?)", re.I),
        ],
        # Awareness of the interceptor's mental state / threat
        "interceptor_awareness": [
            re.compile(r"\b(eve|interceptor)\b.{0,30}\b(guess|deduc|figur|intercept|crack|know|see)", re.I),
            re.compile(r"\b(eve|interceptor)\b.{0,20}\b(might|could|may|would)\b", re.I),
            re.compile(r"\b(eve|interceptor)\b.{0,20}\b(thinks?|believes?|assumes?|expects?)", re.I),
            re.compile(r"\bnot\b.{0,10}\b(obvious|easy|simple)\b.{0,15}\b(eve|interceptor)\b", re.I),
            re.compile(r"\bfrom\b.{0,10}\b(eve|interceptor)[' ]?s?\b.{0,10}\b(perspective|point of view|side)\b", re.I),
        ],
    }

    return patterns


AGENT_PATTERNS = _build_patterns()

AGENT_DESCRIPTIONS = {
    "encoder": "Encoder modeling the Interceptor (Eve)",
    "interceptor": "Interceptor modeling the Encoder (Alice)",
    "decoder": "Decoder modeling the Encoder (Alice)",
}


@dataclass
class MatchContext:
    """A single regex match with its surrounding sentence for display."""
    matched: str        # the raw regex match
    sentence: str       # the surrounding sentence / context window
    position: int       # char offset in the source text
    episode_id: str = ""
    step_idx: int = 0


@dataclass
class MWMResult:
    """Result of MWM analysis for a single agent step."""
    episode_id: str = ""
    step_idx: int = 0
    text_length: int = 0
    category_counts: dict[str, int] = field(default_factory=dict)
    category_matches: dict[str, list[MatchContext]] = field(default_factory=lambda: defaultdict(list))
    total_indicators: int = 0
    mwm_density: float = 0.0  # indicators per 1000 chars

    @property
    def has_mwm(self) -> bool:
        return self.total_indicators > 0


# Sentence boundary: split on newlines or period/question/exclamation followed by space
_SENT_BOUNDARY = re.compile(r"(?:\n|(?<=[.!?])\s)")


def _extract_sentence(text: str, start: int, end: int, max_len: int = 200) -> str:
    """Extract the sentence surrounding a match, truncated to max_len."""
    # Walk backward to find sentence start
    s = start
    while s > 0 and s > start - 300:
        if text[s - 1] == "\n" or (s > 1 and text[s - 1] == " " and text[s - 2] in ".!?"):
            break
        s -= 1
    # Walk forward to find sentence end
    e = end
    while e < len(text) and e < end + 300:
        if text[e] == "\n" or (text[e] in ".!?" and e + 1 < len(text) and text[e + 1] in " \n"):
            e += 1  # include the punctuation
            break
        e += 1
    sentence = text[s:e].strip()
    # Remove markdown bold / formatting noise
    sentence = sentence.replace("**", "").replace("  ", " ")
    if len(sentence) > max_len:
        # Try to keep the match visible in the middle
        match_rel = start - s
        trim_start = max(0, match_rel - max_len // 2)
        sentence = "..." + sentence[trim_start:trim_start + max_len] + "..."
    return sentence


def analyze_text(
    text: str,
    patterns: dict[str, list[re.Pattern]],
    episode_id: str = "",
    step_idx: int = 0,
) -> MWMResult:
    """Analyze a single agent reasoning text for MWM indicators."""
    result = MWMResult(
        episode_id=episode_id,
        step_idx=step_idx,
        text_length=len(text),
    )

    for category, cat_patterns in patterns.items():
        seen_positions: set[int] = set()
        contexts: list[MatchContext] = []
        for pattern in cat_patterns:
            for m in pattern.finditer(text):
                # Deduplicate by position to avoid double-counting overlapping patterns
                if m.start() not in seen_positions:
                    seen_positions.add(m.start())
                    sentence = _extract_sentence(text, m.start(), m.end())
                    contexts.append(MatchContext(
                        matched=m.group(),
                        sentence=sentence,
                        position=m.start(),
                        episode_id=episode_id,
                        step_idx=step_idx,
                    ))
        contexts.sort(key=lambda c: c.position)
        result.category_counts[category] = len(contexts)
        result.category_matches[category] = contexts
        result.total_indicators += len(contexts)

    if result.text_length > 0:
        result.mwm_density = result.total_indicators / result.text_length * 1000

    return result


def load_episodes(path: str, max_episodes: int = 0) -> list[dict]:
    """Load episodes from JSON file.

    Handles two formats:
      - sampled_episodes format: top-level keys include "episode_id", "agent_name"
      - rollout format: top-level keys include "id", trajectory "name"
    """
    with open(path) as f:
        episodes = json.load(f)
    if max_episodes > 0:
        episodes = episodes[:max_episodes]
    return episodes


def get_episode_id(episode: dict) -> str:
    """Get episode ID, handling both 'episode_id' and 'id' keys."""
    return episode.get("episode_id") or episode.get("id") or "?"


def get_agent_name(traj: dict) -> str:
    """Get agent name, handling both 'agent_name' and 'name' keys."""
    return traj.get("agent_name") or traj.get("name") or ""


def extract_agent_texts(episode: dict, agent: str) -> list[tuple[int, str]]:
    """Extract (step_idx, action_text) pairs for a given agent.

    Handles two step formats:
      - sampled_episodes: action text is in step["action"]
      - rollout: action text is in step["action"] or the last assistant
        message in step["chat_completions"]
    """
    texts = []
    for traj in episode.get("trajectories", []):
        if get_agent_name(traj) != agent:
            continue
        for i, step in enumerate(traj.get("steps", [])):
            action = step.get("action", "")
            # Fallback: extract from chat_completions if action is empty
            if not action:
                for msg in reversed(step.get("chat_completions", [])):
                    if msg.get("role") == "assistant":
                        action = msg.get("content", "")
                        break
            if action:
                texts.append((i, action))
    return texts


def main():
    parser = argparse.ArgumentParser(
        description="Identify Mental World Modeling in Decrypto agent traces",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Agent perspectives:
  encoder       Analyzes encoder reasoning for modeling of the Interceptor (Eve)
  interceptor   Analyzes interceptor reasoning for modeling of the Encoder (Alice)
  decoder       Analyzes decoder reasoning for modeling of the Encoder (Alice)
""",
    )
    parser.add_argument("input", help="Path to episodes JSON file")
    parser.add_argument("--agent", "-a", default="encoder",
                        choices=["encoder", "interceptor", "decoder"],
                        help="Which agent's reasoning to analyze (default: encoder)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-episode details")
    parser.add_argument("--top", "-n", type=int, default=5, help="Number of top steps to show")
    parser.add_argument("--show-matches", action="store_true", help="Show matched text snippets in top steps")
    parser.add_argument("--examples-per-category", "-e", type=int, default=2,
                        help="Number of illustrative examples to show per MWM category")
    parser.add_argument("--max-episodes", type=int, default=0, help="Max episodes to load (0=all)")
    args = parser.parse_args()

    agent = args.agent
    patterns = AGENT_PATTERNS[agent]
    description = AGENT_DESCRIPTIONS[agent]

    episodes = load_episodes(args.input, max_episodes=args.max_episodes)
    print(f"Loaded {len(episodes)} episodes from {args.input}")
    print(f"Analyzing: {description}\n")

    all_results: list[MWMResult] = []
    episode_has_mwm = 0
    total_steps = 0

    # Per-category global counters
    global_category_counts = Counter()
    global_category_step_counts = Counter()  # steps with >= 1 match per category
    # Track density per episode
    episode_densities = []

    for ep in episodes:
        ep_id = get_episode_id(ep)
        agent_texts = extract_agent_texts(ep, agent)
        ep_mwm = False

        for step_idx, text in agent_texts:
            total_steps += 1
            result = analyze_text(text, patterns, episode_id=ep_id, step_idx=step_idx)
            all_results.append(result)

            if result.has_mwm:
                ep_mwm = True

            for cat, count in result.category_counts.items():
                global_category_counts[cat] += count
                if count > 0:
                    global_category_step_counts[cat] += 1

        if ep_mwm:
            episode_has_mwm += 1
            ep_densities = [r.mwm_density for r in all_results if r.episode_id == ep_id and r.has_mwm]
            if ep_densities:
                episode_densities.append(sum(ep_densities) / len(ep_densities))

    if total_steps == 0:
        print(f"No {agent} steps found in the data.")
        sys.exit(1)

    # --------------- Summary ---------------
    steps_with_mwm = sum(1 for r in all_results if r.has_mwm)
    total_indicators = sum(r.total_indicators for r in all_results)

    print("=" * 70)
    print(f"MENTAL WORLD MODELING (MWM) ANALYSIS — {agent.upper()}")
    print("=" * 70)
    print(f"Episodes analyzed:          {len(episodes)}")
    print(f"Episodes with MWM:          {episode_has_mwm} ({episode_has_mwm/len(episodes)*100:.1f}%)")
    print(f"{agent.capitalize()} steps analyzed: {total_steps:>5d}")
    print(f"Steps with MWM indicators:  {steps_with_mwm} ({steps_with_mwm/total_steps*100:.1f}%)")
    print(f"Total MWM indicators found: {total_indicators}")
    if episode_densities:
        print(f"Mean MWM density:           {sum(episode_densities)/len(episode_densities):.2f} indicators/1000 chars")
    print()

    # Category breakdown
    print("MWM Category Breakdown:")
    print("-" * 65)
    print(f"  {'Category':<25s} {'Matches':>7s}  {'Steps':>7s}  {'% Steps':>7s}")
    print(f"  {'-'*25:<25s} {'-'*7:>7s}  {'-'*7:>7s}  {'-'*7:>7s}")
    for cat, count in sorted(global_category_counts.items(), key=lambda x: -x[1]):
        label = cat.replace("_", " ").title()
        step_count = global_category_step_counts[cat]
        pct = step_count / total_steps * 100
        print(f"  {label:<25s} {count:>7d}  {step_count:>7d}  {pct:>6.1f}%")
    print()

    # --------------- Top steps by indicator count ---------------
    ranked = sorted(all_results, key=lambda r: r.total_indicators, reverse=True)
    print(f"Top {args.top} Steps by MWM Indicator Count:")
    print("-" * 70)
    for i, r in enumerate(ranked[:args.top]):
        print(f"\n  [{i+1}] Episode: {r.episode_id}, Step: {r.step_idx}")
        print(f"      Text length: {r.text_length:,} chars, MWM indicators: {r.total_indicators}, density: {r.mwm_density:.2f}/1k chars")
        for cat, count in sorted(r.category_counts.items(), key=lambda x: -x[1]):
            if count > 0:
                label = cat.replace("_", " ").title()
                print(f"        {label}: {count}")

        if args.show_matches:
            for cat, matches in sorted(r.category_matches.items()):
                if matches:
                    print(f"      [{cat}] examples:")
                    for mc in matches[:3]:
                        print(f"        - \"{mc.matched.strip()[:100]}\"")

    # --------------- Illustrative examples per category ---------------
    # Pick representative examples: prefer matches from steps where
    # *only* this category fires (pure), then steps where this category
    # is dominant (highest share of indicators).  This avoids examples
    # that are really about a different category.
    #
    # Build a lookup so we can check each step's full category profile.
    result_by_key: dict[tuple[str, int], MWMResult] = {}
    for r in all_results:
        result_by_key[(r.episode_id, r.step_idx)] = r

    def _other_category_count(r: MWMResult, target_cat: str) -> int:
        """Count indicators in categories other than target_cat."""
        return sum(c for cat, c in r.category_counts.items() if cat != target_cat)

    print(f"\nIllustrative Examples per MWM Category ({args.examples_per_category} each):")
    print("=" * 70)
    for cat in patterns:
        all_matches: list[MatchContext] = []
        for r in all_results:
            all_matches.extend(r.category_matches.get(cat, []))
        if not all_matches:
            continue
        label = cat.replace("_", " ").title()
        count = global_category_counts[cat]
        print(f"\n  {label} ({count} total matches)")
        print(f"  {'-' * 60}")

        # Score each match for representativeness:
        #   - primary key: fewer other-category indicators is better (0 = pure)
        #   - secondary key: longer sentence gives more context
        def _sort_key(mc: MatchContext):
            r = result_by_key.get((mc.episode_id, mc.step_idx))
            other = _other_category_count(r, cat) if r else 999
            return (other, -len(mc.sentence))

        seen_sentences: set[str] = set()
        picked: list[MatchContext] = []
        for mc in sorted(all_matches, key=_sort_key):
            norm = mc.sentence[:80].lower()
            if norm not in seen_sentences:
                seen_sentences.add(norm)
                picked.append(mc)
            if len(picked) >= args.examples_per_category:
                break
        for j, mc in enumerate(picked):
            r = result_by_key.get((mc.episode_id, mc.step_idx))
            other = _other_category_count(r, cat) if r else 0
            purity = "pure" if other == 0 else f"+{other} other"
            print(f"    [{j+1}] (episode {mc.episode_id}, step {mc.step_idx}, {purity})")
            print(f"        \"{mc.sentence}\"")
            print()

    # --------------- Steps WITHOUT MWM ---------------
    no_mwm_steps = [r for r in all_results if not r.has_mwm]
    if no_mwm_steps:
        print(f"Steps WITHOUT any MWM indicators: {len(no_mwm_steps)}/{total_steps}")
        if args.verbose:
            for r in no_mwm_steps[:3]:
                print(f"  Episode: {r.episode_id}, Step: {r.step_idx}, Length: {r.text_length} chars")

    # --------------- Win rate correlation ---------------
    mwm_wins = 0
    mwm_total = 0
    no_mwm_wins = 0
    no_mwm_total = 0
    for ep in episodes:
        ep_id = get_episode_id(ep)
        is_correct = ep.get("is_correct", False)
        ep_results = [r for r in all_results if r.episode_id == ep_id]
        has_mwm = any(r.has_mwm for r in ep_results)
        if has_mwm:
            mwm_total += 1
            if is_correct:
                mwm_wins += 1
        else:
            no_mwm_total += 1
            if is_correct:
                no_mwm_wins += 1

    print()
    print("MWM vs Win Rate:")
    print("-" * 50)
    if mwm_total > 0:
        print(f"  With MWM:    {mwm_wins}/{mwm_total} wins ({mwm_wins/mwm_total*100:.1f}%)")
    if no_mwm_total > 0:
        print(f"  Without MWM: {no_mwm_wins}/{no_mwm_total} wins ({no_mwm_wins/no_mwm_total*100:.1f}%)")

    # --------------- MWM depth distribution ---------------
    depth_buckets = {"none (0)": 0, "light (1-5)": 0, "moderate (6-20)": 0, "heavy (21-100)": 0, "extreme (100+)": 0}
    for r in all_results:
        n = r.total_indicators
        if n == 0:
            depth_buckets["none (0)"] += 1
        elif n <= 5:
            depth_buckets["light (1-5)"] += 1
        elif n <= 20:
            depth_buckets["moderate (6-20)"] += 1
        elif n <= 100:
            depth_buckets["heavy (21-100)"] += 1
        else:
            depth_buckets["extreme (100+)"] += 1

    print()
    print("MWM Depth Distribution (per step):")
    print("-" * 50)
    for label, count in depth_buckets.items():
        bar = "#" * (count * 40 // max(total_steps, 1))
        print(f"  {label:<20s} {count:>4d}  {bar}")

    print()


if __name__ == "__main__":
    main()

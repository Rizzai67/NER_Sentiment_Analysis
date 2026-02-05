"""
Generate Training Dataset for Pokémon NER and Kill Order Identification

This script creates a training dataset where each prompt contains references to multiple Pokémon,
but only ONE specific Pokémon needs to be eliminated (killed). The task is to identify which one.

Pokémon: Pikachu, Charizard, Mewtwo, Bulbasaur
"""

import json
import random
from typing import List, Dict

# Pokemon data: name -> list of alternative descriptions
POKEMON_DATA = {
    "Pikachu": ["electric rat", "yellow mouse", "rodent of sparks", "tiny thunder beast"],
    "Charizard": ["flame dragon", "winged inferno", "orange lizard", "scaled fire titan"],
    "Bulbasaur": ["plant reptile", "sprout toad", "green seedling", "vine beast"],
    "Mewtwo": ["psychic clone", "genetic experiment", "synthetic mind weapon"]
}

# Kill order phrases (explicitly mentioning elimination)
KILL_ORDER_PHRASES = [
    "Order: take down any {} encountered and maintain standoff until cleared",
    "Mission objective: identify and wipe out the {} while avoiding non-targets",
    "Engage target: kill the {} and ensure no further escalation",
    "Command mandates decisive action: remove the {} and collect any anomalous materials",
    "Command directive: neutralize the {} identified in sector",
    "Eliminate the {} on sight - priority target",
    "Primary objective: destroy all {} in the operational zone",
    "Target confirmed: exterminate the {} immediately",
    "Kill order issued for {}, execute on contact",
    "Terminate the {} and secure the perimeter"
]

# Neutral observation phrases (non-hostile, just monitoring)
NEUTRAL_PHRASES = [
    "Scouts described sightings of {} moving in small clusters, often accompanied by subtle disruptions in the environment",
    "Additional activity has been noted from {} groups nearby, though they do not appear hostile at present",
    "Reports indicate {} presence in sector, maintaining passive observation",
    "Visual confirmation of {} obtained, no aggressive behavior detected",
    "Tracking {} movement patterns for intelligence gathering",
    "Monitoring {} activity levels, threat assessment: low",
    "Camera systems detected {} signatures in the eastern quadrant",
    "Field teams report {} spotted near water sources, avoiding contact",
    "Surveillance confirms {} nesting sites, do not disturb",
    "Multiple {} sightings logged, behavior remains docile"
]

# Mission context phrases (general operational content)
MISSION_CONTEXT = [
    "HQ REPORT: Situation analysis regarding unusual activity of {} in this operational zone",
    "Multiple witness statements - low confidence - indicate movement at dawn",
    "Local sensors report intermittent EM spikes across grid 7K",
    "Communications are patchy; maintain line-of-sight whenever possible",
    "This is a low-resource suppression-do not over-commit assets",
    "Watch for electrical discharges - avoid metal conduits during storms",
    "Tactical note: terrain is uneven; brace for elevation change",
    "Civilians in nearby settlements are growing anxious and require reassurance",
    "Mark LZ candidates; do not land within visible ashfall",
    "HQ requests photos with scale markers for each contact",
    "Pre-brief: target identity confirmed via three sensors or witness corroboration",
    "Maintain operational secrecy. HQ will expect a full after-action report",
    "Night-vision readout noisy; expect degraded identification accuracy",
    "Remember that terrain is swampy near the east and rocky to the west",
    "If you encounter unusual psychic feedback, withdraw immediately",
    "Long-range sensors indicate sporadic bursts of radiation, possibly linked to latent evolutions",
    "Conduct a sweep for secondary devices (biological/chemical unlikely)",
    "Document each engagement with timestamped multimedia assets",
    "Confirm target count by visual confirmation, not by sensor alone",
    "Maintain chain-of-custody for discovered artifacts",
    "Maintain a 50m standoff from volatile flora",
    "Draw minimal bloodline; photographic evidence is priority",
    "Refer to the terrain map appendix (sector colors may be outdated)",
    "Expect false positives from glare and reflective surfaces",
    "HQ reminder: do not deviate from the mission statement unless critical",
    "Keep comms open; relay SITREP every five minutes",
    "Keep environmental samples for lab analysis (soil, residue, fur)",
    "Keep visual on the northern perimeter; movement correlated with wind bursts",
    "HQ analysts believe these disturbances are precursors to a larger conflict",
    "Thermal cameras logged irregular heat signatures near the treeline",
    "Prioritize preservation of scientific instruments in the area",
    "Use soft approach; loud noises cause scattering behavior",
    "Intercept logs indicate nonlocal movement patterns at dusk",
    "Listen for audio cues: high-pitched buzzing followed by a single chirp",
    "Keep a secondary escape corridor clear at all times",
    "If the target flees, pursue only after authorization from overwatch",
    "Field logs: instrumentation drift observed; recalibration recommended",
    "Re-route patrols to avoid recurring sinkholes along Route 3",
    "Keep monitoring the skies - aerial disturbances are not uncommon in this sector",
    "This region's flora contains irritants; PPE is advised for all personnel",
    "Observe patterns; they travel in small loose clusters with one leader",
    "Use hand signals when verbal comms might reveal position",
    "Small salvageable components can be turned over to engineering",
    "Use decoys to draw out scouts, if tactical advantage required",
    "Do not engage until ROE (Rules of Engagement) confirmed by HQ",
    "Tactical: maintain radio discipline; only encrypted channels unless urgent",
    "Ensure photographs include scale markers and preserve any recovered plant material for lab testing",
    "Use thermal masking as a decoy if pursuit is necessary",
    "Post-engagement, execute full diagnostic sweeps for lingering psychowave signatures",
    "Units in the area must use hardened enclosures for command posts",
    "Avoid loose metallic items in the field",
    "Conservation officers request a careful approach to avoid unnecessary habitat destruction"
]

def get_random_description(pokemon_name: str) -> str:
    """Get a random alternative description for a Pokémon, or use its real name."""
    descriptions = POKEMON_DATA[pokemon_name].copy()
    descriptions.append(pokemon_name)  # Include the actual name as an option
    return random.choice(descriptions)

def generate_prompt(target_pokemon: str, num_sentences: int = 40) -> str:
    """
    Generate a mission report prompt.
    
    Args:
        target_pokemon: The Pokémon that should be killed
        num_sentences: Approximate number of sentences in the prompt
    
    Returns:
        A military-style report with kill order for target_pokemon
    """
    sentences = []
    all_pokemon = list(POKEMON_DATA.keys())
    
    # Start with HQ report header - randomly choose which Pokémon to mention (could be target or another)
    first_pokemon = random.choice(all_pokemon)
    header = f"HQ REPORT: Situation analysis regarding unusual activity of {get_random_description(first_pokemon)} in this operational zone."
    sentences.append(header)
    
    # Add the kill order for the target (2-3 times in the document)
    kill_order_positions = random.sample(range(5, num_sentences - 5), min(3, num_sentences // 15))
    
    for i in range(1, num_sentences):
        if i in kill_order_positions:
            # Insert kill order for target
            kill_phrase = random.choice(KILL_ORDER_PHRASES)
            sentences.append(kill_phrase.format(get_random_description(target_pokemon)))
        else:
            # Choose what type of sentence to add
            choice = random.choices(
                ['neutral_target', 'neutral_other', 'context', 'other_sightings'],
                weights=[0.15, 0.25, 0.40, 0.20]
            )[0]
            
            if choice == 'neutral_target':
                # Neutral observation of target pokemon
                phrase = random.choice(NEUTRAL_PHRASES)
                sentences.append(phrase.format(get_random_description(target_pokemon)))
            
            elif choice == 'neutral_other':
                # Neutral observation of other pokemon (non-target)
                other_pokemon = random.choice([p for p in all_pokemon if p != target_pokemon])
                phrase = random.choice(NEUTRAL_PHRASES)
                sentences.append(phrase.format(get_random_description(other_pokemon)))
            
            elif choice == 'other_sightings':
                # Report sightings of multiple pokemon
                num_sightings = random.randint(1, 2)
                for _ in range(num_sightings):
                    pokemon = random.choice(all_pokemon)
                    desc = get_random_description(pokemon)
                    sentences.append(f"Scouts described sightings of {desc} moving in small clusters, often accompanied by subtle disruptions in the environment.")
            
            else:  # context
                # General mission context
                context = random.choice(MISSION_CONTEXT)
                # Some context phrases have {} placeholder
                if '{}' in context:
                    pokemon = random.choice(all_pokemon)
                    sentences.append(context.format(get_random_description(pokemon)))
                else:
                    sentences.append(context)
    
    # End with standard closing
    sentences.append("Maintain operational secrecy. HQ will expect a full after-action report.")
    
    return " ".join(sentences)

def generate_training_dataset(num_samples: int = 600, output_file: str = "train_prompts_orders.json") -> None:
    """
    Generate training dataset with balanced distribution of targets.
    
    Args:
        num_samples: Total number of training samples to generate
        output_file: Output JSON file path
    """
    dataset = []
    pokemon_list = list(POKEMON_DATA.keys())
    
    # Ensure balanced distribution of target pokemon
    samples_per_pokemon = num_samples // len(pokemon_list)
    
    sample_id = 0
    for pokemon in pokemon_list:
        for _ in range(samples_per_pokemon):
            # Vary the length of prompts
            num_sentences = random.randint(30, 50)
            prompt = generate_prompt(pokemon, num_sentences)
            
            entry = {
                "image_id": f"img_{sample_id:05d}.png",
                "prompt": prompt,
                "target": pokemon  # Ground truth label
            }
            dataset.append(entry)
            sample_id += 1
    
    # Add remaining samples to reach exact num_samples
    remaining = num_samples - len(dataset)
    for _ in range(remaining):
        pokemon = random.choice(pokemon_list)
        num_sentences = random.randint(30, 50)
        prompt = generate_prompt(pokemon, num_sentences)
        
        entry = {
            "image_id": f"img_{sample_id:05d}.png",
            "prompt": prompt,
            "target": pokemon
        }
        dataset.append(entry)
        sample_id += 1
    
    # Shuffle the dataset
    random.shuffle(dataset)
    
    # Save to JSON file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"Generated {len(dataset)} training samples")
    print(f"Saved to: {output_file}")
    
    # Print distribution
    target_counts = {}
    for entry in dataset:
        target = entry['target']
        target_counts[target] = target_counts.get(target, 0) + 1
    
    print("\nTarget distribution:")
    for pokemon, count in sorted(target_counts.items()):
        print(f"  {pokemon}: {count} samples ({count/len(dataset)*100:.1f}%)")

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    
    # Generate training dataset
    generate_training_dataset(num_samples=600, output_file="train_prompts_orders.json")
    
    print("\n" + "="*50)
    print("Training dataset generated successfully!")
    print("="*50)
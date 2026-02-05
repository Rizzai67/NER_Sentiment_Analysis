"""
Identify which Pokemon to kill from mission reports
Works with models trained on JSON dataset
"""

import torch
from transformers import AutoTokenizer
from config import MODEL_NAME, DEVICE, MODEL_SAVE_PATH
from model import PokemonNER


class PokemonIdentifier:
    """
    Identifies target Pokemon from text reports
    """
    
    def __init__(self, model_path=MODEL_SAVE_PATH):
        print("Loading Pokemon identification model...")
        
        # Load saved checkpoint (includes Pokemon mappings)
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        # Extract Pokemon mappings from checkpoint
        self.pokemon_to_id = checkpoint['pokemon_to_id']
        self.id_to_pokemon = checkpoint['id_to_pokemon']
        self.pokemon_list = [self.id_to_pokemon[i] for i in range(len(self.id_to_pokemon))]
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        
        # Initialize model
        self.model = PokemonNER(
            model_name=MODEL_NAME,
            num_pokemon=len(self.pokemon_list)
        ).to(DEVICE)
        
        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model ready. Loaded from {model_path}")
        print(f"Can identify: {', '.join(self.pokemon_list)}")
    
    def identify(self, report_text):
        """
        Identify which Pokemon to target
        
        report_text: mission report string
        
        Returns:
            target_pokemon: name of Pokemon to kill
            confidence: confidence score (0-1)
        """
        
        # Tokenize
        encoding = self.tokenizer(
            report_text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(DEVICE)
        attention_mask = encoding['attention_mask'].to(DEVICE)
        
        # Get prediction
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            
            pred_idx = torch.argmax(probs, dim=1).item()
            confidence = probs[0, pred_idx].item()
        
        target_pokemon = self.id_to_pokemon[str(pred_idx)]
        
        return target_pokemon, confidence
    
    def identify_with_all_scores(self, report_text):
        """
        Get confidence scores for all Pokemon
        
        report_text: mission report
        
        Returns:
            Dictionary with Pokemon -> confidence scores
        """
        
        encoding = self.tokenizer(
            report_text,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(DEVICE)
        attention_mask = encoding['attention_mask'].to(DEVICE)
        
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
        
        # Build score dictionary
        scores = {}
        for i, pokemon in enumerate(self.pokemon_list):
            scores[pokemon] = probs[0, i].item()
        
        return scores
    
    def identify_batch(self, reports):
        """
        Identify Pokemon from multiple reports
        
        reports: list of report strings
        
        Returns:
            List of (pokemon, confidence) tuples
        """
        
        encodings = self.tokenizer(
            reports,
            add_special_tokens=True,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(DEVICE)
        attention_mask = encodings['attention_mask'].to(DEVICE)
        
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            pred_indices = torch.argmax(probs, dim=1)
        
        results = []
        for i in range(len(reports)):
            pokemon = self.id_to_pokemon[str(pred_indices[i].item())]
            confidence = probs[i, pred_indices[i]].item()
            results.append((pokemon, confidence))
        
        return results


if __name__ == "__main__":
    # Example usage
    
    identifier = PokemonIdentifier()
    
    # Example reports
    reports = [
        """HQ REPORT: Situation analysis regarding unusual activity of electric rat in this operational zone. 
        Scouts described sightings of yellow mouse moving in small clusters. Multiple witness statements indicate 
        movement at dawn. Order: take down any electric rat encountered and maintain standoff until cleared.""",
        
        """Field report: flame dragon detected. Additional activity has been noted from winged inferno groups nearby. 
        Command directive: neutralize the flame dragon identified in sector.""",
        
        """HQ REPORT: psychic clone activity confirmed. Genetic experiment spotted in sector 7. 
        Scouts described sightings of psychic clone moving in small clusters. 
        Eliminate the psychic clone on sight - priority target.""",
        
        """Routine patrol: plant reptile observed. Sprout toad moving through area. 
        Scouts described sightings of green seedling. Primary objective: destroy all plant reptile in the operational zone.""",
    ]
    
    print("\n" + "="*70)
    print("POKEMON TARGET IDENTIFICATION SYSTEM")
    print("="*70)
    
    for i, report in enumerate(reports, 1):
        print(f"\nREPORT #{i}:")
        print(f"Text: {report[:100]}...")
        print("-"*70)
        
        # Get basic prediction
        pokemon, confidence = identifier.identify(report)
        
        print(f"TARGET: {pokemon.upper()}")
        print(f"CONFIDENCE: {confidence:.1%}")
        
        # Get all scores
        all_scores = identifier.identify_with_all_scores(report)
        print("\nAll Pokemon scores:")
        sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
        for pkmn, score in sorted_scores:
            bar = "█" * int(score * 20)
            print(f"  {pkmn:12s}: {score:.1%} {bar}")
        
        if confidence > 0.9:
            print("\nSTATUS: HIGH CONFIDENCE - ENGAGE")
        elif confidence > 0.7:
            print("\nSTATUS: MODERATE CONFIDENCE - PROCEED WITH CAUTION")
        else:
            print("\nSTATUS: LOW CONFIDENCE - VERIFY TARGET")
    
    print("\n" + "="*70)
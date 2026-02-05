"""
Configuration file for Pokemon NER (Named Entity Recognition)
Identifies target Pokemon from military reports
"""

# Dictionary mapping each Pokemon to all possible ways it can be mentioned in text
# Matches the 4 Pokemon from the dataset generator
POKEMON_EUPHEMISMS = {
    'Pikachu': ['electric rat', 'yellow mouse', 'rodent of sparks', 'tiny thunder beast', 'Pikachu'],
    'Charizard': ['flame dragon', 'winged inferno', 'orange lizard', 'scaled fire titan', 'Charizard'],
    'Bulbasaur': ['plant reptile', 'sprout toad', 'green seedling', 'vine beast', 'Bulbasaur'],
    'Mewtwo': ['psychic clone', 'genetic experiment', 'synthetic mind weapon', 'Mewtwo']
}

# All possible Pokemon names (our target classes)
POKEMON_LIST = list(POKEMON_EUPHEMISMS.keys())

# Model hyperparameters
MODEL_NAME = 'distilbert-base-uncased'
MAX_LENGTH = 512
BATCH_SIZE = 16
NUM_EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
DROPOUT = 0.3
MAX_GRAD_NORM = 1.0

# Data generation parameters
NUM_TRAIN_SAMPLES = 500
NUM_TEST_SAMPLES = 100

# Device configuration
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# File paths
MODEL_SAVE_PATH = 'pokemon_ner_model.pt'
"""
Genetic Algorithm for LSTM Hyperparameter Optimization
Automatically finds the best model configuration using evolutionary search
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

import json
import random
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
import re
import argparse
import tensorflow as tf

# ============================================================================
# GENETIC ALGORITHM CONFIGURATION
# ============================================================================

class GeneticConfig:
    """Hyperparameter search space"""
    PARAM_RANGES = {
        'max_words': (1000, 10000),      # Vocabulary size
        'max_len': (100, 300),            # Sequence length
        'embedding_dim': (64, 256),       # Embedding dimensions
        'lstm_units': (64, 256),          # LSTM hidden units
        'dropout': (0.1, 0.5),            # Dropout rate
        'batch_size': (32, 128),          # Batch size (must be power of 2)
        'learning_rate': (0.0001, 0.01)   # Learning rate
    }
    
    # GA Parameters
    POPULATION_SIZE = 10
    GENERATIONS = 5
    TOURNAMENT_SIZE = 5
    CROSSOVER_RATE = 0.7
    MUTATION_RATE = 0.2
    ELITE_SIZE = 2
    
    # Training Parameters
    EPOCHS = 3  # Reduced for faster GA iterations
    VALIDATION_SPLIT = 0.2
    DATASET_FRACTION = 1.0  # Use full dataset (set to 0.1 for quick testing)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_preprocess_data(fraction=1.0):
    """Load and preprocess IMDB dataset"""
    print("\n" + "="*70)
    print("LOADING AND PREPROCESSING DATA")
    print("="*70)
    
    # Load dataset
    print(f"\nLoading dataset (using {fraction*100:.0f}% of data)...")
    dataset_path = os.path.join("data", "IMDB Dataset.csv")
    data = pd.read_csv(dataset_path)
    
    if fraction < 1.0:
        data = data.sample(frac=fraction, random_state=42)
    
    print(f"✓ Loaded {len(data)} reviews")
    
    # Clean text
    print("Cleaning text...")
    def clean_text(text):
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.lower()
    
    data['review'] = data['review'].apply(clean_text)
    
    # Encode labels
    data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})
    
    X = data['review'].values
    y = data['sentiment'].values
    
    print(f"✓ Preprocessed {len(X)} reviews")
    
    return X, y

# ============================================================================
# CHROMOSOME (Individual Configuration)
# ============================================================================

class Chromosome:
    """Represents one model configuration"""
    
    def __init__(self, genes=None):
        if genes is None:
            # Random initialization
            self.genes = {
                'max_words': random.randint(*GeneticConfig.PARAM_RANGES['max_words']),
                'max_len': random.randint(*GeneticConfig.PARAM_RANGES['max_len']),
                'embedding_dim': random.choice([64, 128, 256]),
                'lstm_units': random.choice([64, 128, 256]),
                'dropout': round(random.uniform(*GeneticConfig.PARAM_RANGES['dropout']), 2),
                'batch_size': random.choice([32, 64, 128]),
                'learning_rate': round(random.uniform(*GeneticConfig.PARAM_RANGES['learning_rate']), 5)
            }
        else:
            self.genes = genes
        
        self.fitness = 0.0
    
    def __repr__(self):
        return f"Chromosome(fitness={self.fitness:.4f}, genes={self.genes})"

# ============================================================================
# FITNESS EVALUATION
# ============================================================================

def evaluate_fitness(chromosome, X, y):
    """Train model and return validation accuracy as fitness"""
    print(f"\n{'='*70}")
    print(f"Evaluating: {chromosome.genes}")
    print(f"{'='*70}")
    
    try:
        # Tokenization
        tokenizer = Tokenizer(num_words=chromosome.genes['max_words'])
        tokenizer.fit_on_texts(X)
        sequences = tokenizer.texts_to_sequences(X)
        X_padded = pad_sequences(sequences, maxlen=chromosome.genes['max_len'])
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_padded, y, test_size=0.2, random_state=42
        )
        
        # Build model
        model = Sequential([
            Embedding(
                input_dim=chromosome.genes['max_words'],
                output_dim=chromosome.genes['embedding_dim'],
                input_length=chromosome.genes['max_len']
            ),
            LSTM(
                chromosome.genes['lstm_units'],
                dropout=chromosome.genes['dropout'],
                recurrent_dropout=chromosome.genes['dropout']
            ),
            Dense(1, activation='sigmoid')
        ])
        
        # Compile
        optimizer = Adam(learning_rate=chromosome.genes['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        history = model.fit(
            X_train, y_train,
            epochs=GeneticConfig.EPOCHS,
            batch_size=chromosome.genes['batch_size'],
            validation_split=GeneticConfig.VALIDATION_SPLIT,
            verbose=1
        )
        
        # Get validation accuracy (fitness)
        val_accuracy = max(history.history['val_accuracy'])
        
        print(f"✓ Validation Accuracy: {val_accuracy:.4f}")
        
        return val_accuracy
    
    except Exception as e:
        print(f"✗ Error during evaluation: {e}")
        return 0.0  # Return 0 fitness on error

# ============================================================================
# GENETIC OPERATORS
# ============================================================================

def tournament_selection(population, tournament_size):
    """Select best individual from random tournament"""
    tournament = random.sample(population, tournament_size)
    return max(tournament, key=lambda x: x.fitness)

def crossover(parent1, parent2):
    """Single-point crossover"""
    if random.random() > GeneticConfig.CROSSOVER_RATE:
        return Chromosome(parent1.genes.copy()), Chromosome(parent2.genes.copy())
    
    # Random crossover point
    genes = list(parent1.genes.keys())
    crossover_point = random.randint(1, len(genes) - 1)
    
    # Create offspring
    child1_genes = {}
    child2_genes = {}
    
    for i, gene in enumerate(genes):
        if i < crossover_point:
            child1_genes[gene] = parent1.genes[gene]
            child2_genes[gene] = parent2.genes[gene]
        else:
            child1_genes[gene] = parent2.genes[gene]
            child2_genes[gene] = parent1.genes[gene]
    
    return Chromosome(child1_genes), Chromosome(child2_genes)

def mutate(chromosome):
    """Random mutation of genes"""
    if random.random() > GeneticConfig.MUTATION_RATE:
        return chromosome
    
    # Mutate random gene
    gene_to_mutate = random.choice(list(chromosome.genes.keys()))
    
    if gene_to_mutate == 'max_words':
        chromosome.genes[gene_to_mutate] = random.randint(*GeneticConfig.PARAM_RANGES['max_words'])
    elif gene_to_mutate == 'max_len':
        chromosome.genes[gene_to_mutate] = random.randint(*GeneticConfig.PARAM_RANGES['max_len'])
    elif gene_to_mutate == 'embedding_dim':
        chromosome.genes[gene_to_mutate] = random.choice([64, 128, 256])
    elif gene_to_mutate == 'lstm_units':
        chromosome.genes[gene_to_mutate] = random.choice([64, 128, 256])
    elif gene_to_mutate == 'dropout':
        chromosome.genes[gene_to_mutate] = round(random.uniform(*GeneticConfig.PARAM_RANGES['dropout']), 2)
    elif gene_to_mutate == 'batch_size':
        chromosome.genes[gene_to_mutate] = random.choice([32, 64, 128])
    elif gene_to_mutate == 'learning_rate':
        chromosome.genes[gene_to_mutate] = round(random.uniform(*GeneticConfig.PARAM_RANGES['learning_rate']), 5)
    
    return chromosome

# ============================================================================
# GENETIC ALGORITHM
# ============================================================================

def genetic_algorithm(X, y, generations=None, population_size=None):
    """Main genetic algorithm loop"""
    
    generations = generations or GeneticConfig.GENERATIONS
    population_size = population_size or GeneticConfig.POPULATION_SIZE
    
    print("\n" + "="*70)
    print("GENETIC ALGORITHM OPTIMIZATION")
    print("="*70)
    print(f"\nPopulation Size: {population_size}")
    print(f"Generations: {generations}")
    print(f"Crossover Rate: {GeneticConfig.CROSSOVER_RATE}")
    print(f"Mutation Rate: {GeneticConfig.MUTATION_RATE}")
    print(f"Elite Size: {GeneticConfig.ELITE_SIZE}")
    
    # Initialize population
    print("\n" + "-"*70)
    print("INITIALIZING POPULATION")
    print("-"*70)
    population = [Chromosome() for _ in range(population_size)]
    
    # Track progress
    progress = []
    best_overall = None
    
    # Evolution loop
    for generation in range(generations):
        print("\n" + "="*70)
        print(f"GENERATION {generation + 1}/{generations}")
        print("="*70)
        
        # Evaluate fitness
        for i, chromosome in enumerate(population):
            print(f"\n[Individual {i+1}/{population_size}]")
            chromosome.fitness = evaluate_fitness(chromosome, X, y)
        
        # Sort by fitness
        population.sort(key=lambda x: x.fitness, reverse=True)
        
        # Track best
        generation_best = population[0]
        if best_overall is None or generation_best.fitness > best_overall.fitness:
            best_overall = Chromosome(generation_best.genes.copy())
            best_overall.fitness = generation_best.fitness
        
        # Log progress
        avg_fitness = np.mean([c.fitness for c in population])
        progress.append({
            'generation': generation + 1,
            'best_fitness': generation_best.fitness,
            'avg_fitness': avg_fitness,
            'worst_fitness': population[-1].fitness,
            'best_config': generation_best.genes
        })
        
        print("\n" + "-"*70)
        print(f"GENERATION {generation + 1} SUMMARY")
        print("-"*70)
        print(f"Best Fitness: {generation_best.fitness:.4f}")
        print(f"Avg Fitness: {avg_fitness:.4f}")
        print(f"Worst Fitness: {population[-1].fitness:.4f}")
        print(f"Best Config: {generation_best.genes}")
        
        # Check if last generation
        if generation == generations - 1:
            break
        
        # Selection and reproduction
        print("\n" + "-"*70)
        print("CREATING NEXT GENERATION")
        print("-"*70)
        
        new_population = []
        
        # Elitism - keep best individuals
        new_population.extend([
            Chromosome(c.genes.copy()) for c in population[:GeneticConfig.ELITE_SIZE]
        ])
        print(f"✓ Kept {GeneticConfig.ELITE_SIZE} elite individuals")
        
        # Create offspring
        while len(new_population) < population_size:
            # Selection
            parent1 = tournament_selection(population, GeneticConfig.TOURNAMENT_SIZE)
            parent2 = tournament_selection(population, GeneticConfig.TOURNAMENT_SIZE)
            
            # Crossover
            child1, child2 = crossover(parent1, parent2)
            
            # Mutation
            child1 = mutate(child1)
            child2 = mutate(child2)
            
            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)
        
        population = new_population[:population_size]
        print(f"✓ Created {len(population)} offspring")
    
    return best_overall, progress

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    # Detect project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir) if os.path.basename(script_dir) == 'src' else script_dir
    os.chdir(project_root)

    parser = argparse.ArgumentParser(description='Genetic Algorithm for LSTM Optimization')
    parser.add_argument('--generations', type=int, default=GeneticConfig.GENERATIONS,
                        help='Number of generations')
    parser.add_argument('--population', type=int, default=GeneticConfig.POPULATION_SIZE,
                        help='Population size')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode (10%% dataset, 3 generations)')
    args = parser.parse_args()
    
    # Quick mode settings
    if args.quick:
        GeneticConfig.DATASET_FRACTION = 0.1
        args.generations = 3
        args.population = 6
        print("\n🚀 QUICK MODE ENABLED (10% dataset, 3 generations, 6 population)")
    
    print("\n" + "="*70)
    print("GENETIC ALGORITHM FOR LSTM HYPERPARAMETER OPTIMIZATION")
    print("="*70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load data
    X, y = load_and_preprocess_data(fraction=GeneticConfig.DATASET_FRACTION)
    
    # Run genetic algorithm
    best_config, progress = genetic_algorithm(X, y, args.generations, args.population)
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    
    # Save best configuration
    config_file = os.path.join('models', 'best_config.json')
    with open(config_file, 'w') as f:
        json.dump({
            'genes': best_config.genes,
            'fitness': best_config.fitness,
            'timestamp': datetime.now().isoformat()
        }, f, indent=2)
    print(f"✓ Best configuration saved to: {config_file}")
    
    # Save progress
    progress_df = pd.DataFrame(progress)
    progress_file = os.path.join('logs', 'ga_progress.csv')
    progress_df.to_csv(progress_file, index=False)
    print(f"✓ Progress saved to: {progress_file}")
    
    # Final summary
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE!")
    print("="*70)
    print(f"\nBest Configuration Found:")
    print(f"  Fitness (Val Accuracy): {best_config.fitness:.4f} ({best_config.fitness*100:.2f}%)")
    print(f"\nHyperparameters:")
    for param, value in best_config.genes.items():
        print(f"  {param}: {value}")
    
    print(f"\nEnd Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n" + "="*70)
    print("\nNext Steps:")
    print("  1. Review best_config.json for optimal hyperparameters")
    print("  2. Run: python run_notebook.py --use-optimized")
    print("  3. Check ga_progress.csv for evolution details")
    print("="*70)

if __name__ == "__main__":
    main()

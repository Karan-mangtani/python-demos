import numpy as np
import re
import random
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Union, Any

class NGramLanguageModel:
    """
    A simple N-gram language model implementation.
    N-grams are contiguous sequences of n items from a given sample of text.
    This model uses n-1 previous words to predict the next word.
    """
    def __init__(self, n: int = 2):
        """
        Initialize a new N-gram language model.
        
        Args:
            n: The n in n-gram, i.e., the context length. Default is 2 (bigram).
        """
        self.n = n
        self.model = defaultdict(Counter)
        self.vocab = set()
        self.start_token = "<START>"
        self.end_token = "<END>"
        self.total_words = 0
        self.total_sentences = 0
    
    def preprocess(self, text: str) -> List[List[str]]:
        """
        Preprocess text by splitting into sentences and tokenizing.
        
        Args:
            text: The input text to preprocess.
            
        Returns:
            A list of tokenized sentences.
        """
        # Simple sentence splitting (not perfect but works for most cases)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        tokenized_sentences = []
        for sentence in sentences:
            # Skip empty sentences
            if not sentence.strip():
                continue
                
            # Simple tokenization (split by whitespace)
            tokens = sentence.lower().split()
            
            # Filter out empty tokens and punctuation-only tokens
            tokens = [token.strip() for token in tokens]
            tokens = [re.sub(r'[^\w\s]$', '', token) for token in tokens]  # Remove trailing punctuation
            tokens = [token for token in tokens if token]
            
            if tokens:  # Only add non-empty sentences
                tokenized_sentences.append(tokens)
                
        return tokenized_sentences
    
    def train(self, text: str):
        """
        Train the language model on the given text.
        
        Args:
            text: The training text.
        """
        sentences = self.preprocess(text)
        self.total_sentences += len(sentences)
        
        for sentence in sentences:
            # Add start tokens for context
            context = [self.start_token] * (self.n - 1)
            
            # Process each word in the sentence
            for word in sentence + [self.end_token]:
                # Add word to vocabulary
                self.vocab.add(word)
                self.total_words += 1
                
                # Extract the current context (n-1 previous words)
                current_context = tuple(context[-(self.n-1):]) if self.n > 1 else ()
                
                # Update the model with this context -> word mapping
                self.model[current_context][word] += 1
                
                # Update context for next iteration
                context.append(word)
    
    def generate_next_word(self, context: List[str]) -> str:
        """
        Generate the next word given a context.
        
        Args:
            context: A list of words representing the current context.
            
        Returns:
            The predicted next word.
        """
        # Extract the proper context length
        context_key = tuple(context[-(self.n-1):]) if self.n > 1 else ()
        
        # Get the counter for this context
        counter = self.model[context_key]
        
        if not counter:
            # If no data for this context, return a random word from vocabulary
            return random.choice(list(self.vocab)) if self.vocab else ""
        
        # Convert counter to probabilities
        total = sum(counter.values())
        possibilities = [(word, count/total) for word, count in counter.items()]
        
        # Sort by probability
        possibilities.sort(key=lambda x: x[1], reverse=True)
        
        # Choose based on probability
        r = random.random()
        cumulative_prob = 0
        for word, prob in possibilities:
            cumulative_prob += prob
            if r <= cumulative_prob:
                return word
        
        # Fallback (should not reach here)
        return possibilities[0][0] if possibilities else ""
    
    def generate_sentence(self, max_length: int = 20, 
                         temperature: float = 1.0,
                         seed: Optional[List[str]] = None) -> str:
        """
        Generate a sentence using the trained model.
        
        Args:
            max_length: Maximum number of words to generate.
            temperature: Controls randomness (lower is more deterministic).
            seed: Optional seed words to start the generation.
            
        Returns:
            A generated sentence.
        """
        # Initialize context with start tokens
        context = [self.start_token] * (self.n - 1)
        
        # If seed is provided, use it instead
        if seed:
            context = (context + seed)[-self.n+1:]
        
        generated = []
        
        # Generate words up to max_length or until end token
        for _ in range(max_length):
            # Get next word
            next_word = self.generate_next_word(context)
            
            if next_word == self.end_token:
                break
            
            # Add to generated sequence
            generated.append(next_word)
            
            # Update context for next iteration
            context.append(next_word)
            context = context[-(self.n-1):] if self.n > 1 else []
        
        return " ".join(generated)
    
    def perplexity(self, test_text: str) -> float:
        """
        Calculate the perplexity of the model on the test text.
        Perplexity is a measurement of how well the language model
        predicts the sample. Lower perplexity is better.
        
        Args:
            test_text: The text to evaluate.
            
        Returns:
            The perplexity score.
        """
        sentences = self.preprocess(test_text)
        log_likelihood = 0
        token_count = 0
        
        for sentence in sentences:
            # Add start tokens for context
            context = [self.start_token] * (self.n - 1)
            
            # Process each word in the sentence
            for word in sentence + [self.end_token]:
                token_count += 1
                
                # Extract the current context
                current_context = tuple(context[-(self.n-1):]) if self.n > 1 else ()
                
                # Get the probability of this word given the context
                counter = self.model[current_context]
                total = sum(counter.values())
                
                if total > 0 and word in counter:
                    probability = counter[word] / total
                else:
                    # Laplace smoothing for unseen words
                    probability = 1 / (total + len(self.vocab))
                
                log_likelihood += np.log2(probability)
                
                # Update context for next iteration
                context.append(word)
        
        # Calculate perplexity
        return 2 ** (-log_likelihood / token_count) if token_count > 0 else float('inf')

# Example usage
if __name__ == "__main__":
    # Sample text for demonstration
    sample_text = """
    Natural language processing is a field of computer science that focuses on interactions between computers and humans.
    It enables computers to process and analyze large amounts of natural language data.
    Many challenges in NLP involve speech recognition, natural language understanding, and natural language generation.
    """
    
    # Create and train a bigram model
    bigram_model = NGramLanguageModel(n=2)
    bigram_model.train(sample_text)
    
    # Generate some sentences
    print("Generated sentences from bigram model:")
    for _ in range(3):
        sentence = bigram_model.generate_sentence()
        print(f"- {sentence}")
    
    # Create and train a trigram model
    trigram_model = NGramLanguageModel(n=3)
    trigram_model.train(sample_text)
    
    print("\nGenerated sentences from trigram model:")
    for _ in range(3):
        sentence = trigram_model.generate_sentence()
        print(f"- {sentence}")
    
    # Calculate perplexity
    test_text = "Natural language processing enables computers to understand human language."
    bigram_perplexity = bigram_model.perplexity(test_text)
    trigram_perplexity = trigram_model.perplexity(test_text)
    
    print(f"\nBigram model perplexity: {bigram_perplexity:.2f}")
    print(f"Trigram model perplexity: {trigram_perplexity:.2f}")
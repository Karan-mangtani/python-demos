import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import re
import random
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Union, Any

class Dictionary:
    """
    Dictionary class for mapping words to indices and vice versa.
    """
    def __init__(self):
        self.word2idx = {}
        self.idx2word = []
        self.word_count = {}
        
        # Add special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.start_token = "<START>"
        self.end_token = "<END>"
        
        self.add_word(self.pad_token)
        self.add_word(self.unk_token)
        self.add_word(self.start_token)
        self.add_word(self.end_token)
    
    def add_word(self, word):
        """Add a word to the dictionary if it doesn't exist."""
        if word not in self.word2idx:
            self.idx2word.append(word)
            self.word2idx[word] = len(self.idx2word) - 1
            self.word_count[word] = 1
        else:
            self.word_count[word] += 1
        return self.word2idx[word]
    
    def __len__(self):
        return len(self.idx2word)


class RNNLanguageModel(nn.Module):
    """
    Neural language model using RNN (LSTM or GRU) 
    with word embeddings.
    """
    def __init__(self, vocab_size, embed_size=128, hidden_size=256, 
                 num_layers=2, dropout=0.5, rnn_type='LSTM'):
        super(RNNLanguageModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.rnn_type = rnn_type
        
        # Word embeddings layer
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # RNN layer (LSTM or GRU)
        if rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embed_size, hidden_size, num_layers, 
                              dropout=dropout if num_layers > 1 else 0,
                              batch_first=True)
        elif rnn_type == 'GRU':
            self.rnn = nn.GRU(embed_size, hidden_size, num_layers, 
                             dropout=dropout if num_layers > 1 else 0,
                             batch_first=True)
        else:
            raise ValueError("rnn_type must be 'LSTM' or 'GRU'")
        
        # Output layer
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Linear(hidden_size, vocab_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights with small random values."""
        init_range = 0.1
        self.embedding.weight.data.uniform_(-init_range, init_range)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-init_range, init_range)
    
    def forward(self, input_seq, hidden=None):
        """
        Forward pass through the model.
        
        Args:
            input_seq: Input sequence tensor of shape [batch_size, seq_len]
            hidden: Initial hidden state
        
        Returns:
            output: Output tensor of shape [batch_size, seq_len, vocab_size]
            hidden: Final hidden state
        """
        # Get embeddings
        emb = self.embedding(input_seq)  # [batch_size, seq_len, embed_size]
        
        # Run through RNN
        output, hidden = self.rnn(emb, hidden)  # [batch_size, seq_len, hidden_size]
        
        # Apply dropout and decode
        output = self.dropout(output)  # [batch_size, seq_len, hidden_size]
        decoded = self.decoder(output)  # [batch_size, seq_len, vocab_size]
        
        return decoded, hidden
    
    def init_hidden(self, batch_size, device):
        """Initialize hidden state."""
        if self.rnn_type == 'LSTM':
            return (torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device),
                    torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device))
        else:  # GRU
            return torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)


class NeuralLanguageModelTrainer:
    """
    Trainer class for the RNN language model.
    """
    def __init__(self, model, dictionary, device='cpu'):
        self.model = model
        self.dictionary = dictionary
        self.device = device
        self.model.to(device)
        
        # Constants
        self.pad_idx = dictionary.word2idx[dictionary.pad_token]
        self.unk_idx = dictionary.word2idx[dictionary.unk_token]
        self.start_idx = dictionary.word2idx[dictionary.start_token]
        self.end_idx = dictionary.word2idx[dictionary.end_token]
    
    def preprocess(self, text):
        """
        Preprocess text by splitting into sentences and tokenizing.
        
        Args:
            text: The input text to preprocess.
            
        Returns:
            A list of tokenized sentences.
        """
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        tokenized_sentences = []
        for sentence in sentences:
            # Skip empty sentences
            if not sentence.strip():
                continue
                
            # Simple tokenization
            tokens = sentence.lower().split()
            
            # Filter out empty tokens and punctuation-only tokens
            tokens = [token.strip() for token in tokens]
            tokens = [re.sub(r'[^\w\s]$', '', token) for token in tokens]  # Remove trailing punctuation
            tokens = [token for token in tokens if token]
            
            if tokens:  # Only add non-empty sentences
                # Add start and end tokens
                tokens = [self.dictionary.start_token] + tokens + [self.dictionary.end_token]
                tokenized_sentences.append(tokens)
                
        return tokenized_sentences
    
    def tokens_to_indices(self, tokens):
        """Convert tokens to indices."""
        return [self.dictionary.word2idx.get(token, self.unk_idx) for token in tokens]
    
    def build_vocabulary(self, text, min_freq=2):
        """Build vocabulary from the text."""
        sentences = self.preprocess(text)
        word_counts = Counter()
        
        # Count word occurrences
        for sentence in sentences:
            word_counts.update(sentence)
        
        # Add words that meet the minimum frequency
        for word, count in word_counts.items():
            if count >= min_freq:
                self.dictionary.add_word(word)
    
    def prepare_data(self, text, seq_length=20):
        """
        Prepare training data.
        
        Args:
            text: Training text.
            seq_length: Sequence length for batches.
            
        Returns:
            List of input-target tensor pairs.
        """
        sentences = self.preprocess(text)
        data = []
        
        for sentence in sentences:
            indices = self.tokens_to_indices(sentence)
            
            # If the sentence is too short, skip it
            if len(indices) < 3:  # Need at least start, one word, and end
                continue
            
            # Create input-target pairs
            # Input is everything except the last token, target is everything except the first token
            input_seq = indices[:-1]
            target_seq = indices[1:]
            
            data.append((
                torch.LongTensor(input_seq).to(self.device),
                torch.LongTensor(target_seq).to(self.device)
            ))
        
        return data
    
    def prepare_batch(self, batch):
        """
        Prepare a batch by padding sequences.
        
        Args:
            batch: List of (input, target) tensor pairs.
            
        Returns:
            Padded input and target tensors.
        """
        # Sort by length for efficient packing
        batch.sort(key=lambda x: len(x[0]), reverse=True)
        
        # Get input and target sequences
        input_seqs = [pair[0] for pair in batch]
        target_seqs = [pair[1] for pair in batch]
        
        # Find the longest sequence
        max_length = max(len(seq) for seq in input_seqs)
        
        # Pad sequences
        padded_inputs = torch.full((len(batch), max_length), self.pad_idx, dtype=torch.long, device=self.device)
        padded_targets = torch.full((len(batch), max_length), self.pad_idx, dtype=torch.long, device=self.device)
        
        for i, (input_seq, target_seq) in enumerate(zip(input_seqs, target_seqs)):
            padded_inputs[i, :len(input_seq)] = input_seq
            padded_targets[i, :len(target_seq)] = target_seq
            
        return padded_inputs, padded_targets
    
    def train(self, 
             text, 
             epochs=10, 
             batch_size=32, 
             learning_rate=0.001, 
             clip_grad=5.0,
             min_freq=2):
        """
        Train the model.
        
        Args:
            text: Training text.
            epochs: Number of training epochs.
            batch_size: Batch size.
            learning_rate: Learning rate.
            clip_grad: Gradient clipping value.
            min_freq: Minimum word frequency to include in vocabulary.
        """
        # Build vocabulary if needed
        if len(self.dictionary) <= 4:  # Only special tokens
            self.build_vocabulary(text, min_freq)
        
        # Prepare training data
        train_data = self.prepare_data(text)
        
        # Define optimizer and loss function
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)
        
        self.model.train()
        
        for epoch in range(epochs):
            # Shuffle data
            random.shuffle(train_data)
            
            total_loss = 0.0
            total_words = 0
            
            # Process in batches
            for i in range(0, len(train_data), batch_size):
                batch = train_data[i:i+batch_size]
                inputs, targets = self.prepare_batch(batch)
                
                # Reset gradients
                optimizer.zero_grad()
                
                # Initialize hidden state
                hidden = self.model.init_hidden(inputs.size(0), self.device)
                
                # Forward pass
                outputs, hidden = self.model(inputs, hidden)
                
                # Reshape for loss calculation [batch_size*seq_len, vocab_size]
                outputs = outputs.reshape(-1, self.model.vocab_size)
                targets = targets.reshape(-1)
                
                # Calculate loss
                loss = criterion(outputs, targets)
                
                # Backward pass
                loss.backward()
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
                
                # Update parameters
                optimizer.step()
                
                # Track statistics
                total_loss += loss.item() * (targets != self.pad_idx).sum().item()
                total_words += (targets != self.pad_idx).sum().item()
            
            # Print epoch statistics
            avg_loss = total_loss / total_words
            perplexity = np.exp(avg_loss)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f}")
    
    def generate_text(self, seed_text=None, max_length=50, temperature=1.0):
        """
        Generate text using the trained model.
        
        Args:
            seed_text: Optional seed text to start generation.
            max_length: Maximum length of generated text.
            temperature: Controls randomness (lower is more deterministic).
            
        Returns:
            The generated text.
        """
        self.model.eval()
        
        # Initialize with start token if no seed text
        if seed_text is None or len(seed_text.strip()) == 0:
            tokens = [self.dictionary.start_token]
        else:
            # Preprocess seed text
            tokens = self.preprocess(seed_text)[0] if seed_text else [self.dictionary.start_token]
            
            # Keep only the start token if it exists
            if tokens[0] != self.dictionary.start_token:
                tokens = [self.dictionary.start_token] + tokens
        
        # Convert tokens to indices
        input_indices = self.tokens_to_indices(tokens)
        input_tensor = torch.LongTensor([input_indices]).to(self.device)
        
        generated_tokens = tokens.copy()
        
        with torch.no_grad():
            hidden = self.model.init_hidden(1, self.device)
            
            for _ in range(max_length):
                # Forward pass
                output, hidden = self.model(input_tensor, hidden)
                
                # Get the predicted probabilities for the next word
                word_probs = output[0, -1].div(temperature).exp()
                word_probs = word_probs / word_probs.sum()
                
                # Sample from the distribution
                word_idx = torch.multinomial(word_probs, 1)[0].item()
                
                # Stop if end token is generated
                if word_idx == self.end_idx:
                    break
                
                # Add the generated word to the sequence
                generated_tokens.append(self.dictionary.idx2word[word_idx])
                
                # Update input tensor for next step
                input_tensor = torch.LongTensor([[word_idx]]).to(self.device)
        
        # Remove start token and join tokens
        if generated_tokens[0] == self.dictionary.start_token:
            generated_tokens = generated_tokens[1:]
            
        return " ".join(generated_tokens)

    def evaluate(self, test_text):
        """
        Evaluate the model on test text.
        
        Args:
            test_text: The test text to evaluate.
            
        Returns:
            Perplexity score.
        """
        self.model.eval()
        
        # Prepare test data
        test_data = self.prepare_data(test_text)
        
        # Loss function
        criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx, reduction='sum')
        
        total_loss = 0.0
        total_words = 0
        
        with torch.no_grad():
            for input_seq, target_seq in test_data:
                # Add batch dimension
                input_seq = input_seq.unsqueeze(0)
                target_seq = target_seq.unsqueeze(0)
                
                # Initialize hidden state
                hidden = self.model.init_hidden(1, self.device)
                
                # Forward pass
                output, hidden = self.model(input_seq, hidden)
                
                # Reshape for loss calculation
                output = output.reshape(-1, self.model.vocab_size)
                target_seq = target_seq.reshape(-1)
                
                # Calculate loss
                loss = criterion(output, target_seq)
                
                # Update statistics
                total_loss += loss.item()
                total_words += (target_seq != self.pad_idx).sum().item()
        
        # Calculate perplexity
        avg_loss = total_loss / total_words if total_words > 0 else float('inf')
        perplexity = np.exp(avg_loss)
        
        return perplexity

    def save_model(self, path):
        """Save model and dictionary to file."""
        save_dict = {
            'model_state': self.model.state_dict(),
            'model_config': {
                'vocab_size': self.model.vocab_size,
                'embed_size': self.model.embed_size,
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers,
                'dropout_rate': self.model.dropout_rate,
                'rnn_type': self.model.rnn_type
            },
            'dictionary': {
                'word2idx': self.dictionary.word2idx,
                'idx2word': self.dictionary.idx2word,
                'word_count': self.dictionary.word_count
            }
        }
        torch.save(save_dict, path)
    
    def load_model(self, path):
        """Load model and dictionary from file."""
        save_dict = torch.load(path, map_location=self.device)
        
        # Restore dictionary
        self.dictionary.word2idx = save_dict['dictionary']['word2idx']
        self.dictionary.idx2word = save_dict['dictionary']['idx2word']
        self.dictionary.word_count = save_dict['dictionary']['word_count']
        
        # Create and load model
        config = save_dict['model_config']
        self.model = RNNLanguageModel(
            config['vocab_size'],
            config['embed_size'],
            config['hidden_size'],
            config['num_layers'],
            config['dropout_rate'],
            config['rnn_type']
        ).to(self.device)
        
        self.model.load_state_dict(save_dict['model_state'])


# Example usage
if __name__ == "__main__":
    # Check if CUDA is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Sample text for demonstration
    sample_text = """
    Natural language processing is a field of computer science that focuses on interactions between computers and humans.
    It enables computers to process and analyze large amounts of natural language data.
    Many challenges in NLP involve speech recognition, natural language understanding, and natural language generation.
    Machine learning techniques are often used in NLP tasks to learn patterns from data.
    Deep learning approaches have recently led to significant advances in NLP performance.
    Transformer models like BERT and GPT have revolutionized how computers understand and generate text.
    These models can be fine-tuned for specific tasks like question answering, translation, and summarization.
    The field continues to evolve with new research and applications being developed regularly.
    """
    
    # Create dictionary and model
    dictionary = Dictionary()
    
    # Temporary model to determine vocabulary size
    temp_trainer = NeuralLanguageModelTrainer(
        RNNLanguageModel(vocab_size=len(dictionary)), 
        dictionary,
        device
    )
    
    # Build vocabulary
    temp_trainer.build_vocabulary(sample_text, min_freq=1)
    
    # Create the actual model with final vocabulary size
    model = RNNLanguageModel(
        vocab_size=len(dictionary),
        embed_size=64,
        hidden_size=128,
        num_layers=2,
        dropout=0.5,
        rnn_type='LSTM'
    )
    
    # Create trainer
    trainer = NeuralLanguageModelTrainer(model, dictionary, device)
    
    # Train the model
    print("Training the model...")
    trainer.train(sample_text, epochs=50, batch_size=2, learning_rate=0.005)
    
    # Generate some text
    print("\nGenerating text:")
    for i in range(3):
        generated_text = trainer.generate_text(max_length=30, temperature=0.8)
        print(f"Sample {i+1}: {generated_text}")
    
    # Continue generation from seed
    seed_text = "Natural language"
    print(f"\nGenerating text from seed '{seed_text}':")
    generated_text = trainer.generate_text(seed_text, max_length=30, temperature=0.8)
    print(generated_text)
    
    # Evaluate on test text
    test_text = "NLP models can understand and generate human language."
    perplexity = trainer.evaluate(test_text)
    print(f"\nPerplexity on test text: {perplexity:.2f}")
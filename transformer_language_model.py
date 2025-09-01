import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import math
import re
import random
import time
from collections import Counter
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


class PositionalEncoding(nn.Module):
    """
    Positional encoding for the transformer model.
    This adds information about the position of tokens in the sequence.
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape [seq_len, batch_size, d_model]
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class TransformerLanguageModel(nn.Module):
    """
    Transformer-based language model.
    Uses the transformer decoder architecture since language modeling is autoregressive.
    """
    def __init__(self, vocab_size, 
                 d_model=256, 
                 nhead=4, 
                 num_layers=4, 
                 dim_feedforward=1024, 
                 dropout=0.2):
        super(TransformerLanguageModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Word embedding layer
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout)
        
        # Create a transformer decoder layer (masked self-attention)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # (batch, seq, feature) instead of (seq, batch, feature)
        )
        
        # Create the full transformer decoder
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Final linear layer to predict next token
        self.output_layer = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize the weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def generate_square_subsequent_mask(self, sz):
        """Generate a square mask for the sequence. The masked positions are filled with float('-inf')."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def forward(self, src, mask=None):
        """
        Args:
            src: Tensor of shape [batch_size, seq_len]
            mask: Optional mask tensor for causality
            
        Returns:
            output: Tensor of shape [batch_size, seq_len, vocab_size]
        """
        # Create a causal mask if not provided
        if mask is None:
            mask = self.generate_square_subsequent_mask(src.size(1)).to(src.device)
        
        # Convert token indices to embeddings and apply positional encoding
        src = self.embedding(src) * math.sqrt(self.d_model)
        src = self.positional_encoding(src)
        
        # We use the transformer decoder because language modeling is autoregressive
        # We use src as both the source and target as we're just predicting the next token
        output = self.transformer_decoder(
            tgt=src,
            memory=src,  # In a true decoder-only model, memory would be None
            tgt_mask=mask
        )
        
        # Project to vocabulary size
        output = self.output_layer(output)
        
        return output


class TransformerLanguageModelTrainer:
    """
    Trainer class for the transformer language model.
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
    
    def prepare_data(self, text):
        """
        Prepare training data.
        
        Args:
            text: Training text.
            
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
            
            # Input is everything except the last token
            input_seq = torch.LongTensor(indices[:-1]).to(self.device)
            
            # Target is everything except the first token
            target_seq = torch.LongTensor(indices[1:]).to(self.device)
            
            data.append((input_seq, target_seq))
        
        return data
    
    def prepare_batch(self, batch):
        """
        Prepare a batch by padding sequences.
        
        Args:
            batch: List of (input, target) tensor pairs.
            
        Returns:
            Padded input and target tensors.
        """
        # Sort by length for more efficient processing
        batch.sort(key=lambda x: len(x[0]), reverse=True)
        
        # Get input and target sequences
        input_seqs = [pair[0] for pair in batch]
        target_seqs = [pair[1] for pair in batch]
        
        # Find the longest sequence
        max_length = max(len(seq) for seq in input_seqs)
        
        # Pad sequences
        padded_inputs = torch.full((len(batch), max_length), self.pad_idx, dtype=torch.long, device=self.device)
        padded_targets = torch.full((len(batch), max_length), self.pad_idx, dtype=torch.long, device=self.device)
        
        # Fill the tensors with actual data
        for i, (input_seq, target_seq) in enumerate(zip(input_seqs, target_seqs)):
            padded_inputs[i, :len(input_seq)] = input_seq
            padded_targets[i, :len(target_seq)] = target_seq
            
        return padded_inputs, padded_targets
    
    def train(self, 
             text, 
             epochs=10, 
             batch_size=32, 
             learning_rate=0.0001, 
             clip_grad=1.0,
             min_freq=2,
             warmup_steps=4000):
        """
        Train the model.
        
        Args:
            text: Training text.
            epochs: Number of training epochs.
            batch_size: Batch size.
            learning_rate: Peak learning rate (after warmup).
            clip_grad: Gradient clipping value.
            min_freq: Minimum word frequency to include in vocabulary.
            warmup_steps: Number of warmup steps for learning rate scheduler.
        """
        # Build vocabulary if needed
        if len(self.dictionary) <= 4:  # Only special tokens
            self.build_vocabulary(text, min_freq)
        
        # Prepare training data
        train_data = self.prepare_data(text)
        
        # Define optimizer and scheduler for learning rate
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
        
        # Custom learning rate scheduler - linear warmup followed by inverse square root decay
        def lr_lambda(step):
            # Linear warmup for warmup_steps steps, then decay
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            return (warmup_steps ** 0.5) * (step ** -0.5)
            
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        # Loss function
        criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)
        
        self.model.train()
        
        step = 0
        for epoch in range(epochs):
            # Shuffle data
            random.shuffle(train_data)
            
            total_loss = 0.0
            total_tokens = 0
            start_time = time.time()
            
            # Process in batches
            for i in range(0, len(train_data), batch_size):
                batch = train_data[i:i+batch_size]
                inputs, targets = self.prepare_batch(batch)
                
                # Reset gradients
                optimizer.zero_grad()
                
                # Create causal mask to prevent attending to future tokens
                mask = self.model.generate_square_subsequent_mask(inputs.size(1)).to(self.device)
                
                # Forward pass
                outputs = self.model(inputs, mask)
                
                # Reshape for loss calculation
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
                scheduler.step()
                
                # Track statistics
                num_tokens = (targets != self.pad_idx).sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
                
                step += 1
                
                # Periodically print stats
                if i % (100 * batch_size) == 0 and i > 0:
                    elapsed = time.time() - start_time
                    ms_per_batch = elapsed * 1000 / (i // batch_size)
                    cur_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
                    ppl = np.exp(cur_loss)
                    print(f"Epoch {epoch+1}, Batch {i//batch_size}/{len(train_data)//batch_size}, "
                         f"Loss: {cur_loss:.4f}, Perplexity: {ppl:.2f}, {ms_per_batch:.2f} ms/batch, "
                         f"LR: {scheduler.get_last_lr()[0]:.6f}")
            
            # Epoch statistics
            avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
            perplexity = np.exp(avg_loss)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f} | "
                 f"Time: {time.time() - start_time:.2f}s")
    
    def generate_text(self, seed_text=None, max_length=50, temperature=1.0, top_k=40, top_p=0.9):
        """
        Generate text using the trained model with nucleus sampling.
        
        Args:
            seed_text: Optional seed text to start generation.
            max_length: Maximum length of generated text.
            temperature: Controls randomness (lower is more deterministic).
            top_k: Number of highest probability tokens to consider for sampling.
            top_p: Cumulative probability threshold for nucleus sampling.
            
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
            
            # Make sure we have the start token
            if tokens[0] != self.dictionary.start_token:
                tokens = [self.dictionary.start_token] + tokens
        
        # Convert tokens to indices
        input_indices = self.tokens_to_indices(tokens)
        input_tensor = torch.LongTensor([input_indices]).to(self.device)
        
        generated_tokens = tokens.copy()
        
        with torch.no_grad():
            for _ in range(max_length):
                # Create causal mask
                mask = self.model.generate_square_subsequent_mask(input_tensor.size(1)).to(self.device)
                
                # Forward pass
                output = self.model(input_tensor, mask)
                
                # Get the predicted probabilities for the next token
                logits = output[0, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                    logits[indices_to_remove] = float('-inf')
                
                # Apply top-p (nucleus) filtering
                if top_p > 0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Shift the indices to the right to keep also the first token above the threshold
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[indices_to_remove] = float('-inf')
                
                # Convert to probabilities
                probs = F.softmax(logits, dim=-1)
                
                # Sample from the distribution
                next_token = torch.multinomial(probs, 1)[0]
                
                # Stop if end token is generated
                if next_token.item() == self.end_idx:
                    break
                
                # Add the generated token to the sequence
                generated_tokens.append(self.dictionary.idx2word[next_token.item()])
                
                # Update input tensor for next step
                input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
        
        # Remove start token and join tokens
        if generated_tokens[0] == self.dictionary.start_token:
            generated_tokens = generated_tokens[1:]
            
        return " ".join(generated_tokens)
    
    def evaluate(self, test_text):
        """
        Evaluate the model on test text and calculate perplexity.
        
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
        total_tokens = 0
        
        with torch.no_grad():
            for input_seq, target_seq in test_data:
                # Add batch dimension
                input_seq = input_seq.unsqueeze(0)
                target_seq = target_seq.unsqueeze(0)
                
                # Create mask
                mask = self.model.generate_square_subsequent_mask(input_seq.size(1)).to(self.device)
                
                # Forward pass
                output = self.model(input_seq, mask)
                
                # Reshape for loss calculation
                output = output.view(-1, self.model.vocab_size)
                target_seq = target_seq.view(-1)
                
                # Calculate loss
                loss = criterion(output, target_seq)
                
                # Update statistics
                total_loss += loss.item()
                total_tokens += (target_seq != self.pad_idx).sum().item()
        
        # Calculate perplexity
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = np.exp(avg_loss)
        
        return perplexity
    
    def save_model(self, path):
        """Save model and dictionary to file."""
        save_dict = {
            'model_state': self.model.state_dict(),
            'model_config': {
                'vocab_size': self.model.vocab_size,
                'd_model': self.model.d_model,
            },
            'dictionary': {
                'word2idx': self.dictionary.word2idx,
                'idx2word': self.dictionary.idx2word,
                'word_count': self.dictionary.word_count
            }
        }
        torch.save(save_dict, path)
    
    def load_model(self, path, transformer_kwargs=None):
        """Load model and dictionary from file."""
        save_dict = torch.load(path, map_location=self.device)
        
        # Restore dictionary
        self.dictionary.word2idx = save_dict['dictionary']['word2idx']
        self.dictionary.idx2word = save_dict['dictionary']['idx2word']
        self.dictionary.word_count = save_dict['dictionary']['word_count']
        
        # Create and load model
        config = save_dict['model_config']
        
        if transformer_kwargs is None:
            transformer_kwargs = {}
        
        self.model = TransformerLanguageModel(
            config['vocab_size'],
            d_model=config.get('d_model', 256),
            **transformer_kwargs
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
    
    # Temporary trainer to build vocabulary
    temp_model = TransformerLanguageModel(vocab_size=len(dictionary))
    temp_trainer = TransformerLanguageModelTrainer(temp_model, dictionary, device)
    
    # Build vocabulary
    temp_trainer.build_vocabulary(sample_text, min_freq=1)
    
    # Create the actual model with final vocabulary size
    model = TransformerLanguageModel(
        vocab_size=len(dictionary),
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.2
    )
    
    # Create trainer
    trainer = TransformerLanguageModelTrainer(model, dictionary, device)
    
    # Train the model
    print("Training the model...")
    trainer.train(
        sample_text, 
        epochs=15, 
        batch_size=4, 
        learning_rate=0.0005,
        warmup_steps=100
    )
    
    # Generate some text
    print("\nGenerating text:")
    for i in range(3):
        generated_text = trainer.generate_text(
            max_length=30,
            temperature=0.8,
            top_k=20,
            top_p=0.9
        )
        print(f"Sample {i+1}: {generated_text}")
    
    # Continue generation from seed
    seed_text = "Natural language"
    print(f"\nGenerating text from seed '{seed_text}':")
    generated_text = trainer.generate_text(
        seed_text,
        max_length=30,
        temperature=0.8
    )
    print(generated_text)
    
    # Evaluate on test text
    test_text = "NLP models can understand and generate human language."
    perplexity = trainer.evaluate(test_text)
    print(f"\nPerplexity on test text: {perplexity:.2f}")
    
    # Save the model
    # trainer.save_model("transformer_language_model.pt")
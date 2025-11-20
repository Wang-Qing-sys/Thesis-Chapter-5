import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj
from typing import Optional, Tuple, List

class EMGLCN(nn.Module):
    """
    Enhanced Multi-Graph Learning Convolutional Network (EMGLCN) module
    for spatial-temporal graph modeling and feature extraction.
    """
    def __init__(self, num_views: int, input_dim: int, hidden_dim: int, 
                 output_dim: int, num_layers: int = 2):
        super(EMGLCN, self).__init__()
        self.num_views = num_views
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        
        # Multi-view graph learning parameters
        self.view_weights = nn.Parameter(torch.ones(num_views) / num_views)
        self.view_projections = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim) for _ in range(num_views)
        ])
        self.alpha = nn.Parameter(torch.randn(hidden_dim, 1))
        
        # Graph convolutional layers
        self.gcn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_channels = hidden_dim * num_views if i == 0 else hidden_dim
            self.gcn_layers.append(GCNConv(in_channels, hidden_dim))
        
        # Output layer
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x_list: List[torch.Tensor], edge_indices: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x_list: List of node features for each view [num_views x (num_nodes, input_dim)]
            edge_indices: List of edge indices for each view [num_views x (2, num_edges)]
            
        Returns:
            Output node representations (num_nodes, output_dim)
        """
        # Step 1: Project each view to common hidden dimension
        projected_views = []
        for v in range(self.num_views):
            projected = self.view_projections[v](x_list[v])  # (num_nodes, hidden_dim)
            projected_views.append(projected)
        
        # Step 2: Learn graph structure for each view
        learned_graphs = []
        for v in range(self.num_views):
            # Equation 7: Calculate learned graph structure
            diff = projected_views[v].unsqueeze(1) - projected_views[v].unsqueeze(0)  # (num_nodes, num_nodes, hidden_dim)
            distance = torch.abs(diff) @ self.alpha  # (num_nodes, num_nodes, 1)
            s_v = F.softmax(F.relu(distance.squeeze(-1)), dim=1)  # (num_nodes, num_nodes)
            
            # If original adjacency is available, apply constraint (Equation 11)
            adj = to_dense_adj(edge_indices[v], max_num_nodes=x_list[v].size(0))[0]
            if adj.sum() > 0:
                s_v = adj * s_v
                s_v = s_v / s_v.sum(dim=1, keepdim=True)
            
            learned_graphs.append(s_v)
        
        # Step 3: Fuse multi-view graphs (Equation 13)
        weights = F.softmax(self.view_weights, dim=0)
        s_fused = sum(w * s for w, s in zip(weights, learned_graphs))
        
        # Step 4: Graph convolution with learned structure
        x_concat = torch.cat(projected_views, dim=1)  # (num_nodes, num_views * hidden_dim)
        
        for i, conv in enumerate(self.gcn_layers):
            if i == 0:
                x = conv(x_concat, edge_indices[0])  # Use any edge_index for initialization
            else:
                # Use the learned fused graph structure
                edge_index = s_fused.nonzero().t().contiguous()
                x = conv(x, edge_index)
            x = F.relu(x)
        
        # Final output projection
        output = self.output_proj(x)
        
        return output

class DMGNN(nn.Module):
    """
    Dynamic Multi-Graph Neural Network module for capturing cross time and dimensional correlations.
    """
    def __init__(self, node_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super(DMGNN, self).__init__()
        self.node_dim = node_dim
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        
        # Heterogeneous Graph Fusion (HGF) components
        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)
        self.v_proj = nn.Linear(node_dim, node_dim)
        
        # Local convolution for HGF
        self.local_conv = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # Gating Graph Generation (GGG) components
        self.gating_proj = nn.Linear(node_dim, node_dim)
        
        # Information Aggregation (IA) components
        self.out_proj = nn.Linear(node_dim, node_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, adj_tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Node features (batch_size, num_nodes, node_dim)
            adj_tensors: List of adjacency tensors for different graphs
                        Each tensor is (batch_size, num_nodes, num_nodes)
                        
        Returns:
            Aggregated node states (batch_size, num_nodes, node_dim)
        """
        batch_size, num_nodes, _ = x.shape
        
        # Heterogeneous Graph Fusion (HGF)
        # Global attention-based features
        q = self.q_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        
        # Compute attention scores (Equation 21)
        attn_scores = torch.einsum('bqhd,bkhd->bhqk', q, k) / (self.head_dim ** 0.5)
        
        # Apply adjacency masks from different graphs
        adj_stack = torch.stack(adj_tensors, dim=1)  # (batch_size, num_graphs, num_nodes, num_nodes)
        adj_stack = adj_stack.unsqueeze(1)  # (batch_size, 1, num_graphs, num_nodes, num_nodes)
        attn_scores = attn_scores.unsqueeze(2) + torch.log(adj_stack + 1e-9)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Compute global features
        global_features = torch.einsum('bhgqk,bkhd->bgqhd', attn_weights, v)
        global_features = global_features.reshape(batch_size, num_nodes, -1)  # (batch_size, num_nodes, node_dim)
        
        # Local convolution features (Equation 22)
        adj_mean = adj_stack.mean(dim=2)  # (batch_size, 1, num_nodes, num_nodes)
        adj_max = adj_stack.max(dim=2)[0]
        adj_min = adj_stack.min(dim=2)[0]
        
        pooled = torch.cat([adj_mean, adj_max, adj_min], dim=1)  # (batch_size, 3, num_nodes, num_nodes)
        local_features = self.local_conv(pooled.unsqueeze(1))  # (batch_size, 3, num_nodes, num_nodes)
        local_features = local_features.mean(dim=1)  # (batch_size, num_nodes, num_nodes)
        local_features = torch.bmm(local_features, x)  # (batch_size, num_nodes, node_dim)
        
        # Fuse global and local features (Equation 23)
        fused_features = self.dropout(torch.cat([global_features, local_features], dim=-1))
        fused_features = F.gelu(fused_features)
        
        # Gating Graph Generation (GGG) (Equations 24-26)
        gate = torch.sigmoid(self.gating_proj(x))  # (batch_size, num_nodes, node_dim)
        gated_features = gate * fused_features
        
        # Information Aggregation (IA) (Equation 31)
        node_states = self.out_proj(gated_features)
        node_states = F.gelu(node_states)
        
        return node_states

class TAA(nn.Module):
    """
    Temporal-Awareness Attention module for capturing temporal patterns in HRV data.
    """
    def __init__(self, input_dim: int, num_heads: int = 4, conv_kernel: int = 3, dropout: float = 0.1):
        super(TAA, self).__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        self.conv_kernel = conv_kernel
        
        # Convolutional self-attention components
        self.q_conv = nn.Conv1d(input_dim, input_dim, kernel_size=conv_kernel, padding=conv_kernel//2)
        self.k_conv = nn.Conv1d(input_dim, input_dim, kernel_size=conv_kernel, padding=conv_kernel//2)
        self.v_conv = nn.Conv1d(input_dim, input_dim, kernel_size=1)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(input_dim)
        
        # Output projection
        self.out_proj = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input sequence (batch_size, seq_len, input_dim)
            mask: Optional mask for future timesteps (seq_len, seq_len)
            
        Returns:
            Output sequence with temporal attention (batch_size, seq_len, input_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Convolutional projections (Equation 33)
        q = self.q_conv(x.transpose(1, 2)).transpose(1, 2)  # (batch_size, seq_len, input_dim)
        k = self.k_conv(x.transpose(1, 2)).transpose(1, 2)
        v = self.v_conv(x.transpose(1, 2)).transpose(1, 2)
        
        # Split into multiple heads
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores (Equation 32)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # Apply mask to prevent future information leakage (Equation 34)
        if mask is None:
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)  # (batch_size, num_heads, seq_len, head_dim)
        output = output.transpose(1, 2).contiguous()  # (batch_size, seq_len, num_heads, head_dim)
        output = output.view(batch_size, seq_len, -1)  # (batch_size, seq_len, input_dim)
        
        # Output projection
        output = self.out_proj(output)
        
        return output

class PKGRF(nn.Module):
    """
    Prior Knowledge Guided Recalibration Fusion module for incorporating domain knowledge.
    """
    def __init__(self, input_dim: int, prior_dim: int, output_dim: int, num_heads: int = 4):
        super(PKGRF, self).__init__()
        self.input_dim = input_dim
        self.prior_dim = prior_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        
        # Prior knowledge embedding
        self.prior_embed = nn.Linear(prior_dim, input_dim)
        
        # Attention mechanism for fusion
        self.q_proj = nn.Linear(input_dim, input_dim)
        self.k_proj = nn.Linear(input_dim, input_dim)
        self.v_proj = nn.Linear(input_dim, input_dim)
        
        # Output projection
        self.out_proj = nn.Linear(input_dim, output_dim)
        
    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (batch_size, seq_len, input_dim)
            prior: Prior knowledge features (batch_size, prior_dim)
            
        Returns:
            Fused output with prior knowledge (batch_size, seq_len, output_dim)
        """
        # Embed prior knowledge (Equation 39)
        prior_embedded = self.prior_embed(prior).unsqueeze(1)  # (batch_size, 1, input_dim)
        
        # Compute attention between input and prior (Equation 40)
        q = self.q_proj(x)  # (batch_size, seq_len, input_dim)
        k = self.k_proj(prior_embedded)  # (batch_size, 1, input_dim)
        v = self.v_proj(prior_embedded)  # (batch_size, 1, input_dim)
        
        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.input_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch_size, seq_len, 1)
        
        # Apply attention
        attended = torch.matmul(attn_weights, v)  # (batch_size, seq_len, input_dim)
        
        # Residual connection and output projection
        output = x + attended
        output = self.out_proj(output)  # (batch_size, seq_len, output_dim)
        
        return output

class PositionalEncoding(nn.Module):
    """
    Positional encoding for temporal sequences.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            
        Returns:
            Position-encoded tensor (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:x.size(1)]
        return x

class VHDP(nn.Module):
    """
    The complete VHDP framework combining EMGLCN, DMGNN, TAA and PKGRF modules.
    """
    def __init__(self, num_views: int, input_dim: int, hidden_dim: int, output_dim: int,
                 prior_dim: int, num_nodes: int, num_heads: int = 4, dropout: float = 0.1):
        super(VHDP, self).__init__()
        self.num_views = num_views
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.prior_dim = prior_dim
        self.num_nodes = num_nodes
        self.num_heads = num_heads
        
        # EMGLCN module for spatial-temporal graph modeling
        self.emglcn = EMGLCN(num_views, input_dim, hidden_dim, hidden_dim)
        
        # DMGNN module for dynamic multi-graph modeling
        self.dmgnn = DMGNN(hidden_dim, num_heads, dropout)
        
        # TAA modules for original and first-order difference sequences
        self.taa_original = TAA(hidden_dim, num_heads, dropout=dropout)
        self.taa_diff = TAA(hidden_dim, num_heads, dropout=dropout)
        
        # PKGRF module for prior knowledge fusion
        self.pkgrf = PKGRF(hidden_dim, prior_dim, output_dim, num_heads)
        
        # Output layers
        self.final_proj = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x_list: List[torch.Tensor], edge_indices: List[torch.Tensor],
                prior: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_list: List of input sequences for each view [num_views x (batch_size, num_nodes, seq_len, input_dim)]
            edge_indices: List of edge indices for each view [num_views x (2, num_edges)]
            prior: Prior knowledge features (batch_size, prior_dim)
            
        Returns:
            Predicted output (batch_size, num_nodes, output_dim)
        """
        batch_size, num_nodes, seq_len, _ = x_list[0].shape
        
        # Process each timestep with EMGLCN
        node_features = []
        for t in range(seq_len):
            # Get features for current timestep from all views
            x_t_list = [x_list[v][:, :, t, :] for v in range(self.num_views)]
            
            # Process with EMGLCN
            h_t = self.emglcn(x_t_list, edge_indices)  # (batch_size, num_nodes, hidden_dim)
            node_features.append(h_t.unsqueeze(2))  # Add timestep dimension
            
        # Stack across timesteps
        node_features = torch.cat(node_features, dim=2)  # (batch_size, num_nodes, seq_len, hidden_dim)
        
        # Prepare adjacency tensors for DMGNN
        adj_tensors = []
        for v in range(self.num_views):
            adj = to_dense_adj(edge_indices[v], max_num_nodes=num_nodes)[0]  # (num_nodes, num_nodes)
            adj = adj.unsqueeze(0).repeat(batch_size, 1, 1)  # (batch_size, num_nodes, num_nodes)
            adj_tensors.append(adj)
        
        # Process with DMGNN
        node_states = []
        for t in range(seq_len):
            h_t = node_features[:, :, t, :]  # (batch_size, num_nodes, hidden_dim)
            s_t = self.dmgnn(h_t, adj_tensors)  # (batch_size, num_nodes, hidden_dim)
            node_states.append(s_t.unsqueeze(2))  # Add timestep dimension
            
        node_states = torch.cat(node_states, dim=2)  # (batch_size, num_nodes, seq_len, hidden_dim)
        
        # Process with TAA modules
        # Original sequence
        original_seq = node_states.permute(0, 2, 1, 3)  # (batch_size, seq_len, num_nodes, hidden_dim)
        original_seq = original_seq.reshape(batch_size * seq_len, num_nodes, -1)
        original_attn = self.taa_original(original_seq)
        original_attn = original_attn.reshape(batch_size, seq_len, num_nodes, -1)
        original_attn = original_attn.permute(0, 2, 1, 3)  # (batch_size, num_nodes, seq_len, hidden_dim)
        
        # First-order difference sequence
        diff_seq = node_states.diff(dim=2)  # Compute differences along time dimension
        diff_seq = diff_seq.permute(0, 2, 1, 3)  # (batch_size, seq_len-1, num_nodes, hidden_dim)
        diff_seq = diff_seq.reshape(batch_size * (seq_len-1), num_nodes, -1)
        diff_attn = self.taa_diff(diff_seq)
        diff_attn = diff_attn.reshape(batch_size, (seq_len-1), num_nodes, -1)
        diff_attn = diff_attn.permute(0, 2, 1, 3)  # (batch_size, num_nodes, seq_len-1, hidden_dim)
        
        # Pad diff_attn to match original sequence length
        diff_attn_padded = torch.zeros_like(original_attn)
        diff_attn_padded[:, :, 1:, :] = diff_attn
        
        # Combine attention outputs (Equation 38)
        taa_output = original_attn + diff_attn_padded
        
        # Process with PKGRF
        # Average over time dimension
        taa_avg = taa_output.mean(dim=2)  # (batch_size, num_nodes, hidden_dim)
        
        # Apply prior knowledge guided recalibration
        pkgrf_output = self.pkgrf(taa_avg, prior)  # (batch_size, num_nodes, output_dim)
        
        # Final projection
        output = self.final_proj(pkgrf_output)
        
        return output

class VHDPTrainer:
    """
    Trainer class for the VHDP framework.
    """
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, 
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.criterion = nn.MSELoss()
        
    def train_step(self, data: dict) -> Tuple[float, float, float]:
        """
        Perform a single training step.
        
        Args:
            data: Dictionary containing:
                - x_list: List of input sequences for each view
                - edge_indices: List of edge indices for each view
                - prior: Prior knowledge features
                - y: Target values
                
        Returns:
            Tuple of (loss, mse, mae)
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move data to device
        x_list = [x.to(self.device) for x in data['x_list']]
        edge_indices = [e.to(self.device) for e in data['edge_indices']]
        prior = data['prior'].to(self.device)
        y = data['y'].to(self.device)
        
        # Forward pass
        pred = self.model(x_list, edge_indices, prior)
        
        # Compute loss
        loss = self.criterion(pred, y)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
            
        # Compute metrics
        mse = loss.item()
        mae = F.l1_loss(pred, y).item()
        
        return loss.item(), mse, mae
    
    def evaluate(self, dataloader: torch.utils.data.DataLoader) -> Tuple[float, float, float]:
        """
        Evaluate the model on a given dataset.
        
        Args:
            dataloader: DataLoader for evaluation data
            
        Returns:
            Tuple of (loss, mse, mae, r2)
        """
        self.model.eval()
        total_loss = 0.0
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for data in dataloader:
                # Move data to device
                x_list = [x.to(self.device) for x in data['x_list']]
                edge_indices = [e.to(self.device) for e in data['edge_indices']]
                prior = data['prior'].to(self.device)
                y = data['y'].to(self.device)
                
                # Forward pass
                pred = self.model(x_list, edge_indices, prior)
                
                # Compute metrics
                batch_size = y.size(0)
                total_samples += batch_size
                
                loss = self.criterion(pred, y)
                total_loss += loss.item() * batch_size
                
                mse = F.mse_loss(pred, y)
                total_mse += mse.item() * batch_size
                
                mae = F.l1_loss(pred, y)
                total_mae += mae.item() * batch_size
        
        avg_loss = total_loss / total_samples
        avg_mse = total_mse / total_samples
        avg_mae = total_mae / total_samples
        
        return avg_loss, avg_mse, avg_mae

def train_vhdp(model: nn.Module, train_loader: torch.utils.data.DataLoader,
               val_loader: torch.utils.data.DataLoader, epochs: int,
               learning_rate: float = 0.001, patience: int = 5) -> dict:
    """
    Train the VHDP model with early stopping.
    
    Args:
        model: VHDP model instance
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        epochs: Maximum number of epochs
        learning_rate: Initial learning rate
        patience: Number of epochs to wait before early stopping
        
    Returns:
        Dictionary containing training history and best model weights
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=patience//2, factor=0.5)
    trainer = VHDPTrainer(model, optimizer, scheduler)
    
    best_val_loss = float('inf')
    best_weights = None
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_mse': [], 'val_mse': [], 'train_mae': [], 'val_mae': []}
    
    for epoch in range(epochs):
        # Training
        epoch_train_loss = 0.0
        epoch_train_mse = 0.0
        epoch_train_mae = 0.0
        train_batches = 0
        
        for data in train_loader:
            loss, mse, mae = trainer.train_step(data)
            epoch_train_loss += loss
            epoch_train_mse += mse
            epoch_train_mae += mae
            train_batches += 1
            
        avg_train_loss = epoch_train_loss / train_batches
        avg_train_mse = epoch_train_mse / train_batches
        avg_train_mae = epoch_train_mae / train_batches
        
        # Validation
        val_loss, val_mse, val_mae = trainer.evaluate(val_loader)
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['train_mse'].append(avg_train_mse)
        history['val_mse'].append(val_mse)
        history['train_mae'].append(avg_train_mae)
        history['val_mae'].append(val_mae)
        
        # Print progress
        print(f"Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {avg_train_loss:.4f}, MSE: {avg_train_mse:.4f}, MAE: {avg_train_mae:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, MSE: {val_mse:.4f}, MAE: {val_mae:.4f}")
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
    
    return {
        'history': history,
        'best_weights': best_weights,
        'best_val_loss': best_val_loss
    }

def test_vhdp(model: nn.Module, test_loader: torch.utils.data.DataLoader) -> dict:
    """
    Test the VHDP model and compute evaluation metrics.
    
    Args:
        model: Trained VHDP model
        test_loader: DataLoader for test data
        
    Returns:
        Dictionary containing test metrics
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    
    total_mse = 0.0
    total_mae = 0.0
    total_rse = 0.0
    total_r2 = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for data in test_loader:
            # Move data to device
            x_list = [x.to(device) for x in data['x_list']]
            edge_indices = [e.to(device) for e in data['edge_indices']]
            prior = data['prior'].to(device)
            y = data['y'].to(device)
            
            # Forward pass
            pred = model(x_list, edge_indices, prior)
            
            # Compute metrics
            batch_size = y.size(0)
            total_samples += batch_size
            
            # MSE
            mse = F.mse_loss(pred, y)
            total_mse += mse.item() * batch_size
            
            # MAE
            mae = F.l1_loss(pred, y)
            total_mae += mae.item() * batch_size
            
            # RSE
            rse = torch.sqrt(F.mse_loss(pred, y, reduction='sum') / (batch_size - 2))
            total_rse += rse.item() * batch_size
            
            # R-squared
            y_mean = y.mean(dim=0, keepdim=True)
            ss_total = ((y - y_mean) ** 2).sum()
            ss_res = ((y - pred) ** 2).sum()
            r2 = 1 - (ss_res / (ss_total + 1e-9))
            total_r2 += r2.item() * batch_size
    
    avg_mse = total_mse / total_samples
    avg_mae = total_mae / total_samples
    avg_rse = total_rse / total_samples
    avg_r2 = total_r2 / total_samples
    
    return {
        'mse': avg_mse,
        'mae': avg_mae,
        'rse': avg_rse,
        'r2': avg_r2
    }

def save_model(model: nn.Module, path: str):
    """
    Save the model to a file.
    
    Args:
        model: Model to save
        path: Path to save the model
    """
    torch.save(model.state_dict(), path)

def load_model(model: nn.Module, path: str) -> nn.Module:
    """
    Load a model from a file.
    
    Args:
        model: Model instance to load weights into
        path: Path to saved model weights
        
    Returns:
        Model with loaded weights
    """
    model.load_state_dict(torch.load(path))
    return model

# Example usage
if __name__ == "__main__":
    # Configuration
    num_views = 3  # Number of views in the data
    input_dim = 10  # Input feature dimension
    hidden_dim = 64  # Hidden dimension
    output_dim = 1  # Output dimension (HRV prediction)
    prior_dim = 5  # Prior knowledge feature dimension
    num_nodes = 32  # Number of nodes in the graph
    num_heads = 4  # Number of attention heads
    batch_size = 16  # Batch size
    seq_len = 24  # Sequence length (lookback window)
    
    # Create model
    model = VHDP(num_views, input_dim, hidden_dim, output_dim, prior_dim, num_nodes, num_heads)
    
    # Example data (in practice, you would use a proper dataset)
    # For demonstration, we create random data
    x_list = [torch.randn(batch_size, num_nodes, seq_len, input_dim) for _ in range(num_views)]
    edge_indices = [torch.randint(0, num_nodes, (2, 50)) for _ in range(num_views)]
    prior = torch.randn(batch_size, prior_dim)
    y = torch.randn(batch_size, num_nodes, output_dim)
    
    # Create a simple DataLoader
    class SimpleDataset(torch.utils.data.Dataset):
        def __init__(self, x_list, edge_indices, prior, y, num_samples=100):
            self.x_list = x_list
            self.edge_indices = edge_indices
            self.prior = prior
            self.y = y
            self.num_samples = num_samples
            
        def __len__(self):
            return self.num_samples
            
        def __getitem__(self, idx):
            return {
                'x_list': [x[idx % len(x)] for x in self.x_list],
                'edge_indices': self.edge_indices,
                'prior': self.prior[idx % len(self.prior)],
                'y': self.y[idx % len(self.y)]
            }
    
    dataset = SimpleDataset(x_list, edge_indices, prior, y)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Train the model (in practice, you would use separate train/val/test loaders)
    train_history = train_vhdp(model, dataloader, dataloader, epochs=10)
    
    # Test the model
    test_metrics = test_vhdp(model, dataloader)
    print("Test Metrics:", test_metrics)
    
    # Save the model
    save_model(model, "vhdp_model.pth")
    
    # Load the model
    loaded_model = VHDP(num_views, input_dim, hidden_dim, output_dim, prior_dim, num_nodes, num_heads)
    loaded_model = load_model(loaded_model, "vhdp_model.pth")
"""
GCN-based models for graph-level regression.

Provides:
- ConvGraphEncoder: Configurable GCN encoder with global pooling
- GSGE_MM_model: Multi-modal model combining GCN, MLP, and AttentiveFP
"""

import torch
from torch import nn
from torch_geometric.nn import (
    GCNConv,
    global_mean_pool,
    global_add_pool,
    global_max_pool,
)
from GSGE import GSGE_Embedding, GSGE


class ConvGraphEncoder(nn.Module):
    """
    Graph Convolutional Network encoder with flexible pooling strategies.

    Args:
        in_channels: Number of input node features
        hidden_channels: Hidden layer dimension (default: 512)
        out_channels: Output embedding dimension (default: 512)
        num_layers: Number of GCN layers (default: 3)
        dropout: Dropout probability (default: 0.1)
        use_embedding_layer: Enable embedding layer for node features
        vocab_size: Vocabulary size for embedding (if use_embedding_layer=True)
        embedding_dim: Embedding dimension (default: 128)
        emb_layer: Pre-defined embedding layer (optional)
        use_residual: Enable residual connections (default: False)
        use_residual_gate: Enable learnable residual gating (default: False)
        global_pooling: Pooling strategy ('mean', 'sum', 'max', 'concat')
    """

    def __init__(
        self,
        in_channels,
        hidden_channels=512,
        out_channels=512,
        num_layers=3,
        dropout=0.1,
        use_embedding_layer=False,
        vocab_size=None,
        embedding_dim=128,
        emb_layer=None,
        use_residual=False,
        use_residual_gate=False,
        global_pooling="mean",
    ):
        super().__init__()

        self.use_embedding_layer = use_embedding_layer
        self.dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.use_residual = use_residual
        self.use_residual_gate = use_residual_gate
        self.global_pooling = global_pooling.lower()

        self.output_dim = (
            out_channels if global_pooling != "concat" else out_channels * 3
        )

        if use_embedding_layer:
            if isinstance(use_embedding_layer, dict):
                embedding_name = use_embedding_layer.get("embedding_name", False)
                if embedding_name == "GSGE_Embedding":
                    gsge = GSGE(GSGE_load_path=use_embedding_layer["GSGE_load_path"])
                    look_up_table = use_embedding_layer.get(
                        "look_up_table", "embeddings"
                    )

                    if look_up_table == "descriptors_and_embeddings":
                        look_up_table = gsge.get_fragment_descriptors_and_embeddings()
                    elif look_up_table == "descriptors":
                        look_up_table = gsge.get_fragment_descriptors()
                    elif look_up_table == "embeddings":
                        look_up_table = gsge.get_fragment_embeddings()
                    else:
                        print(
                            'Warning: unrecognized look_up_table option, using default "embeddings"'
                        )
                        look_up_table = gsge.get_fragment_embeddings()

                    emb_size = look_up_table.shape[1]
                    self.embedding = GSGE_Embedding(
                        0, emb_size, 0, look_up_table, only_token2vec=True, no_grad=True
                    )
                    effective_in_channels = emb_size
            else:
                if vocab_size is None and emb_layer is None:
                    raise ValueError(
                        "vocab_size must be provided when use_embedding_layer=True"
                    )
                self.embedding = (
                    nn.Embedding(vocab_size, embedding_dim)
                    if emb_layer is None
                    else emb_layer
                )
                effective_in_channels = embedding_dim
        else:
            effective_in_channels = in_channels

        self.initial_channels = effective_in_channels

        # Build GCN layers
        self.convs.append(GCNConv(effective_in_channels, hidden_channels))
        self.norms.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.norms.append(nn.BatchNorm1d(out_channels))

        self.activation = nn.ReLU()

        # Residuals
        self.res_proj = None
        if use_residual and effective_in_channels != out_channels:
            self.res_proj = nn.Linear(effective_in_channels, out_channels)

        if use_residual and use_residual_gate:
            self.residual_gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        if self.use_embedding_layer:
            x = self.embedding(x)
            if x.dim() == 3 and x.size(1) == 1:
                x = x.squeeze(1)

        if self.use_residual:
            x_res = x

        for conv, norm in zip(self.convs[:-1], self.norms[:-1]):
            x = conv(x, edge_index)
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)

        x = self.convs[-1](x, edge_index)
        x = self.norms[-1](x)

        if self.use_residual:
            if self.res_proj is not None:
                x_res = self.res_proj(x_res)
            if self.use_residual_gate:
                res_scale = torch.sigmoid(self.residual_gate)
                x = x + res_scale * x_res
            else:
                x = x + x_res

        if self.global_pooling == "mean":
            x_pooled = global_mean_pool(x, batch)
        elif self.global_pooling == "sum":
            x_pooled = global_add_pool(x, batch)
        elif self.global_pooling == "max":
            x_pooled = global_max_pool(x, batch)
        elif self.global_pooling == "concat":
            x_pooled = torch.cat(
                [
                    global_mean_pool(x, batch),
                    global_add_pool(x, batch),
                    global_max_pool(x, batch),
                ],
                dim=1,
            )
        else:
            raise ValueError(f"Invalid global_pooling mode: {self.global_pooling}")

        return x_pooled


class GSGE_MM_model(nn.Module):
    """
    Multi-modal model combining graph encoder, descriptor MLP, and AttentiveFP.

    Wrapper model that fuses representations from multiple input modalities through
    a final MLP layer.

    Args:
        transformer_args: Transformer configuration (not currently used)
        gnn_args: GNN encoder configuration dict
        desc_mlp_args: Descriptor MLP configuration dict
        cycl_conv_args: Cyclical convolution config (not currently used)
        attentiveFP_args: AttentiveFP configuration dict
        fusion_mlp_args: Final fusion MLP configuration dict
    """

    def __init__(
        self,
        transformer_args=None,
        gnn_args=None,
        desc_mlp_args=None,
        cycl_conv_args=None,
        attentiveFP_args=None,
        fusion_mlp_args={},
    ):
        super().__init__()

        # Import init_model from parent package to avoid circular import
        from gsge_benchmark.models import init_model
        from gsge_benchmark.models.mlp import MLP
        from gsge_benchmark.models.attentivefp import AttentiveFP_

        self.transformer_args = transformer_args
        self.gnn_args = gnn_args
        self.cycl_conv_args = cycl_conv_args
        self.desc_mlp_args = desc_mlp_args
        self.attentiveFP_args = attentiveFP_args
        self.fusion_mlp_args = fusion_mlp_args

        mlp_input_dim = 0

        if desc_mlp_args is not None:
            self.desc_mlp = MLP(**desc_mlp_args)
            mlp_input_dim += self.desc_mlp.output_dim

        if attentiveFP_args is not None:
            self.attentiveFP = AttentiveFP_(**attentiveFP_args)
            mlp_input_dim += self.attentiveFP.output_dim

        if gnn_args is not None:
            self.graph_mlp = init_model(
                gnn_args["gnn_encoder_name"], gnn_args["gnn_encoder_args"]
            )
            mlp_input_dim += self.graph_mlp.output_dim

        # Fusion model
        self.mlp = MLP(input_dim=mlp_input_dim, **fusion_mlp_args)

    def forward(self, x):
        features = []

        # Handle GNN
        if self.gnn_args is not None:
            data_gnn = (
                x["x"]
                if any(
                    [
                        self.desc_mlp_args,
                        self.cycl_conv_args,
                        self.attentiveFP_args,
                        self.transformer_args,
                    ]
                )
                else x
            )
            x_graph_model = self.graph_mlp(data_gnn)
            features.append(x_graph_model)

        # Handle transformer
        if self.transformer_args is not None:
            data_transformer_ = (
                x
                if any(
                    [
                        self.desc_mlp_args,
                        self.gnn_args,
                        self.cycl_conv_args,
                        self.attentiveFP_args,
                    ]
                )
                else x
            )
            tf_node_features = data_transformer_["x2"]
            tf_bond_features = data_transformer_["x3"]
            tf_graph_distance = data_transformer_["x4"]
            tf_attention_mask = data_transformer_["x5"]
            x_transformer_model = self.transformer(
                tf_node_features, tf_bond_features, tf_graph_distance, tf_attention_mask
            )
            features.append(x_transformer_model)

        # Handle Descriptor MLP
        if self.desc_mlp_args is not None:
            data_desc = (
                x["x1"]
                if any(
                    [
                        self.gnn_args,
                        self.cycl_conv_args,
                        self.attentiveFP_args,
                        self.transformer_args,
                    ]
                )
                else x
            )
            desc_x = self.desc_mlp(data_desc)
            features.append(desc_x)

        # Handle Cyclical Convolution
        if self.cycl_conv_args is not None:
            data_cycl = (
                x["x"]
                if any(
                    [
                        self.gnn_args,
                        self.desc_mlp_args,
                        self.attentiveFP_args,
                        self.transformer_args,
                    ]
                )
                else x
            )
            cycl_conv_x = self.cycl_conv(data_cycl)
            features.append(cycl_conv_x)

        # Handle AttentiveFP
        if self.attentiveFP_args is not None:
            if self.desc_mlp_args is None:
                data_attn = x["x1"]
            else:
                data_attn = x["x2"]
            if all(
                [
                    self.gnn_args is None,
                    self.cycl_conv_args is None,
                    self.desc_mlp_args is None,
                    self.transformer_args is None,
                ]
            ):
                data_attn = x
            attentive_fp_x = self.attentiveFP(data_attn)
            features.append(attentive_fp_x)

        # Combine and pass through final MLP
        x_combined = torch.cat(features, dim=1)
        x_out = self.mlp(x_combined)

        return x_out

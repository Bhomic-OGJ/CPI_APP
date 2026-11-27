#!/usr/bin/env python3
"""
Streamlit Web Portal for Compound-Protein Interaction Prediction
Supports multiple trained models and interactive molecule drawing
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool
from transformers import BertTokenizer, BertModel

import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Draw
from rdkit import DataStructs
from sklearn.preprocessing import StandardScaler

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="CPI Prediction Portal",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #4a5568;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    .prediction-result {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        border-radius: 25px;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# ===============================
# FEATURE EXTRACTION FUNCTIONS
# ===============================

def smiles_to_graph(smiles):
    """Convert SMILES to graph data for GNN models"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    x = []
    for atom in mol.GetAtoms():
        x.append([
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            int(atom.GetHybridization())
        ])
    x = torch.tensor(x, dtype=torch.float)

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append([float(bond.GetBondTypeAsDouble())])
        edge_attr.append([float(bond.GetBondTypeAsDouble())])

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def morgan_fp(smiles, n_bits=2048):
    """Extract Morgan fingerprint"""
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def ecfp_fp(smiles, n_bits=2048):
    """Extract ECFP fingerprint"""
    mol = Chem.MolFromSmiles(smiles)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 3, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

def maccs_fp(smiles):
    """Extract MACCS keys fingerprint"""
    mol = Chem.MolFromSmiles(smiles)
    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros((167,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

AA = 'ACDEFGHIKLMNPQRSTVWY'

SAMPLE_PROTEINS = {
    "CSK": (
        "MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL"
    ),
    "MC1R": (
        "MAVQGSQRRLLGSLNSTPTAIPQLGLAANQTGARCLEVSISDGLFLSLGLVSLVENALVVATIAKNRNLHSPMYCFICCLALSDLLVSGSNVLETAVILLLEAGALVARAAVLQQLDNVIDVITCSSMLSSLCFLGAIAVDRYISIFYALRYHSIVTLPRARRAVAAIWVASVVFSTLFIAYYDHVAVLLCLVVFFLAMLVLMAVLYVHMLARACQHAQGIARLHKRQRPVHQGFGLKGAVTLTILLGIFFLCWGPFFLHLTLIVLCPEHPTCGCIFKNFNLFLALIICNAIIDPLIYAFHSQELRRTLKEVLTCSW"
    ),
    "KCNN4": (
        "MGGDLVLGLGALRRRKRLLEQEKSLAGWALVLAGTGIGLMVLHAEMLWFGGCSWALYLFLVKCTISISTFLLLCLIVAFHAKEVQLFMTDNGLRDWRVALTGRQAAQIVLELVVCGLHPAPVRGPPCVQDLGAPLTSPQPWPGFLGQGEALLSLAMLLRLYLVPRAVLLRSGVLLNASYRSIGALNQVRFRHWFVAKLYMNTHPGRLLLGLTLGLWLTTAWVLSVAERQAVNATGHLSDTLWLIPITFLTIGYGDVVPGTMWGKIVCLCTGVMGVCCTALLVAVVARKLEFNKAEKHVHNFMMDIQYTKEMKESAARVLQEAWMFYKHTRRKESHAARRHQRKLLAAINAFRQVRLKHRKLREQVNSMVDISKMHMILYDLQQNLSSSHRALEKQIDTLAGKLDALTELLSTALGPRQLPEPSQQSK"
    ),
    "MAPT": (
        "MAEPRQEFEVMEDHAGTYGLGDRKDQGGYTMHQDQEGDTDAGLKESPLQTPTEDGSEEPGSETSDAKSTPTAEDVTAPLVDEGAPGKQAAAQPHTEIPEGTTAEEAGIGDTPSLEDEAAGHVTQEPESGKVVQEGFLREPGPPGLSHQLMSGMPGAPLLPEGPREATRQPSGTGPEDTEGGRHAPELLKHQLLGDLHQEGPPLKGAGGKERPGSKEEVDEDRDVDESSPQDSPPSKASPAQDGRPPQTAAREATSIPGFPAEGAIPLPVDFLSKVSTEIPASEPDGPSVGRAKGQDAPLEFTFHVEITPNVQKEQAHSEEHLGRAAFPGAPGEGPEARGPSLGEDTKEADLPEPSEKQPAAAPRGKPVSRVPQLKARMVSKSKDGTGSDDKKAKTSTRSSAKTLKNRPCLSPKHPTPGSSDPLIQPSSPAVCPEPPSSPKYVSSVTSRTGSSGAKEMKLKGADGKTKIATPRGAAPPGQKGQANATRIPAKTPPAPKTPPSSGEPPKSGDRSGYSSPGSPGTPGSRSRTPSLPTPPTREPKKVAVVRTPPKSPSSAKSRLQTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSKDNIKHVPGGGSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIETHKLTFRENAKAKTDHGAEIVYKSPVVSGDTSPRHLSNVSSTGSIDMVDSPQLATLADEVSASLAKQGL"
    ),
}

def protein_aac(seq):
    """Amino Acid Composition"""
    seq = seq.upper()
    if len(seq) == 0:
        return np.zeros((len(AA),), dtype=np.float32)
    return np.array([seq.count(a)/len(seq) for a in AA], dtype=np.float32)

def protein_pcp(seq):
    """Physicochemical Properties"""
    seq = seq.upper()
    if len(seq) == 0:
        return np.zeros(5, dtype=np.float32)
    
    pos_charged = seq.count('K') + seq.count('R')
    neg_charged = seq.count('D') + seq.count('E')
    hydrophobic = seq.count('A') + seq.count('V') + seq.count('L') + seq.count('I') + seq.count('M') + seq.count('F') + seq.count('W') + seq.count('P')
    
    return np.array([
        pos_charged / len(seq),
        neg_charged / len(seq),
        hydrophobic / len(seq),
        len(seq) / 1000.0,  # normalized length
        (pos_charged - neg_charged) / max(len(seq), 1)
    ], dtype=np.float32)

# ===============================
# MODEL ARCHITECTURES
# ===============================

class GNNWithSimpleProtein(nn.Module):
    """GNN for compound + simple protein features"""
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(4, 128)
        self.conv2 = GCNConv(128, 128)
        
        protein_dim = 20 + 5  # AAC + PCP
        fusion_dim = 128 + protein_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
    
    def forward(self, batch):
        x = F.relu(self.conv1(batch.x, batch.edge_index))
        x = F.relu(self.conv2(x, batch.edge_index))
        gnn_emb = global_mean_pool(x, batch.batch)
        
        aac = batch.aac.squeeze(1)
        pcp = batch.pcp.squeeze(1)
        protein_emb = torch.cat([aac, pcp], dim=1)
        
        fusion = torch.cat([gnn_emb, protein_emb], dim=1)
        return self.classifier(fusion).squeeze()

class ProteinWithSimpleCompound(nn.Module):
    """Protein BERT + simple compound features"""
    def __init__(self):
        super().__init__()
        try:
            self.tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
            self.model = BertModel.from_pretrained("Rostlab/prot_bert")
            for p in self.model.parameters():
                p.requires_grad = False
        except Exception as e:
            st.error(f"Error loading protein BERT model: {e}")
            raise
        
        compound_dim = 2048  # Morgan FP
        protein_dim = 1024 + 20  # BERT + AAC
        fusion_dim = protein_dim + compound_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    
    def forward(self, batch):
        seqs = [" ".join(list(s)) for s in batch.protein_seq]
        inputs = self.tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = self.model(**inputs)
        prot_emb = out.last_hidden_state[:, 0, :]
        aac = batch.aac.squeeze(1)
        protein_features = torch.cat([prot_emb, aac], dim=1)
        
        compound_fp = batch.fp.squeeze(1)
        
        fusion = torch.cat([protein_features, compound_fp], dim=1)
        return self.classifier(fusion).squeeze()

class SimpleConcatenationFusion(nn.Module):
    """Simple concatenation of compound and protein features"""
    def __init__(self):
        super().__init__()
        self.gnn = GCNConv(4, 128)
        self.gnn2 = GCNConv(128, 128)
        try:
            self.protein_tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
            self.bert = BertModel.from_pretrained("Rostlab/prot_bert")
            for p in self.bert.parameters():
                p.requires_grad = False
        except Exception as e:
            st.error(f"Error loading protein BERT model: {e}")
            raise
        
        fusion_dim = 128 + 2048 + 1024 + 20  # gnn + fp + prot + aac
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    
    def forward(self, batch):
        gnn_emb = F.relu(self.gnn(batch.x, batch.edge_index))
        gnn_emb = F.relu(self.gnn2(gnn_emb, batch.edge_index))
        gnn_emb = global_mean_pool(gnn_emb, batch.batch)
        fp = batch.fp.squeeze(1)
        
        seqs = [" ".join(list(s)) for s in batch.protein_seq]
        inputs = self.protein_tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prot_emb = self.bert(**inputs).last_hidden_state[:, 0, :]
        aac = batch.aac.squeeze(1)
        
        fusion = torch.cat([gnn_emb, fp, prot_emb, aac], dim=1)
        return self.classifier(fusion).squeeze()

class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query, key, value):
        attn_out, _ = self.attn(query, key, value)
        return self.norm(attn_out + query)

class HybridCPI(nn.Module):
    """HybridCPI with cross-attention"""
    def __init__(self):
        super().__init__()
        self.gnn = GCNConv(4, 128)
        self.gnn2 = GCNConv(128, 128)
        try:
            self.protein_tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
            self.bert = BertModel.from_pretrained("Rostlab/prot_bert")
            for p in self.bert.parameters():
                p.requires_grad = False
        except Exception as e:
            st.error(f"Error loading protein BERT model: {e}")
            raise

        compound_dim = 128 + 2048
        protein_dim = 1024 + 20
        self.cross_attn = CrossAttention(embed_dim=compound_dim, num_heads=8)
        self.protein_proj = nn.Linear(protein_dim, compound_dim)

        fusion_dim = compound_dim + protein_dim + compound_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, batch):
        gnn_emb = F.relu(self.gnn(batch.x, batch.edge_index))
        gnn_emb = F.relu(self.gnn2(gnn_emb, batch.edge_index))
        gnn_emb = global_mean_pool(gnn_emb, batch.batch)
        fp = batch.fp
        
        seqs = [" ".join(list(s)) for s in batch.protein_seq]
        inputs = self.protein_tokenizer(
            seqs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prot_emb = self.bert(**inputs).last_hidden_state[:, 0, :]
        aac = batch.aac

        compound_emb = torch.cat([gnn_emb, fp.squeeze(1)], dim=1).unsqueeze(1)
        protein_emb_raw = torch.cat([prot_emb, aac.squeeze(1)], dim=1)
        protein_emb = self.protein_proj(protein_emb_raw).unsqueeze(1)

        cross_out = self.cross_attn(compound_emb, protein_emb, protein_emb).squeeze(1)
        fusion = torch.cat([gnn_emb, fp.squeeze(1), prot_emb, aac.squeeze(1), cross_out], dim=1)

        return self.classifier(fusion).squeeze()

# ===============================
# MODEL LOADING FUNCTIONS
# ===============================

@st.cache_resource
def load_classical_models():
    """Load classical ML models"""
    models = {}
    model_dir = "NOVEL/saved_models/classical"
    
    try:
        models['SVM (RBF)'] = joblib.load(f"{model_dir}/SVM_(RBF).joblib")
        models['Random Forest'] = joblib.load(f"{model_dir}/Random_Forest.joblib")
        models['Logistic Regression'] = joblib.load(f"{model_dir}/Logistic_Regression.joblib")
        models['scaler'] = joblib.load(f"{model_dir}/standard_scaler.joblib")
    except Exception as e:
        st.error(f"Error loading classical models: {e}")
    
    return models

@st.cache_resource
def load_dl_models():
    """Load deep learning models"""
    models = {}
    
    try:
        # Check if updated models exist first
        updated_model_dir = "NOVEL/Updated_DL_saved_models"
        original_model_dir = "NOVEL/saved_models/dl"
        
        if os.path.exists(f"{updated_model_dir}/best_GNN_+_Simple_Protein.pt"):
            model_dir = updated_model_dir
            model_files = {
                'FusionCPI_V1': ('best_GNN_+_Simple_Protein.pt', GNNWithSimpleProtein),
                'Protein + Simple Compound': ('best_Protein_+_Simple_Compound.pt', ProteinWithSimpleCompound),
                'Fusion': ('best_Simple_Concatenation.pt', SimpleConcatenationFusion),
            }
            for name, (filename, model_class) in model_files.items():
                model_path = f"{model_dir}/{filename}"
                if os.path.exists(model_path):
                    model = model_class().to(device)
                    model.load_state_dict(torch.load(model_path, map_location=device))
                    model.eval()
                    models[name] = model
            
        else:
            # Load original models
            model_dir = original_model_dir
            
            # GNN with Simple Protein
            gnn_protein = GNNWithSimpleProtein().to(device)
            gnn_protein.load_state_dict(torch.load(f"{model_dir}/simple_gnn_state_dict.pt", map_location=device))
            gnn_protein.eval()
            models['GNN + Simple Protein'] = gnn_protein
            
            # Protein with Simple Compound
            protein_compound = ProteinWithSimpleCompound().to(device)
            protein_compound.load_state_dict(torch.load(f"{model_dir}/best_Protein_+_Simple_Compound.pt", map_location=device))
            protein_compound.eval()
            models['Protein + Simple Compound'] = protein_compound
            
            # Simple Concatenation
            simple_concat = SimpleConcatenationFusion().to(device)
            simple_concat.load_state_dict(torch.load(f"{model_dir}/simple_concat_state_dict.pt", map_location=device))
            simple_concat.eval()
            models['Fusion'] = simple_concat
            
            # HybridCPI
            hybrid_cpi = HybridCPI().to(device)
            hybrid_cpi.load_state_dict(torch.load(f"{model_dir}/hybrid_cpi_state_dict.pt", map_location=device))
            hybrid_cpi.eval()
            models['HybridCPI Cross-Attention'] = hybrid_cpi
        
    except Exception as e:
        st.error(f"Error loading deep learning models: {e}")
    
    return models

# ===============================
# PREDICTION FUNCTIONS
# ===============================

def predict_classical_model(smiles, protein_seq, model_name, models):
    """Predict using classical ML models"""
    try:
        # Extract features
        comp_fp = morgan_fp(smiles)
        prot_aac = protein_aac(protein_seq)
        prot_pcp = protein_pcp(protein_seq)
        
        features = np.concatenate([comp_fp, prot_aac, prot_pcp]).reshape(1, -1)
        
        # Normalize features
        features_scaled = models['scaler'].transform(features)
        
        # Predict
        model = models[model_name]
        prob = model.predict_proba(features_scaled)[0, 1]
        pred = model.predict(features_scaled)[0]
        
        return prob, pred
        
    except Exception as e:
        st.error(f"Error in classical prediction: {e}")
        return None, None

def predict_dl_model(smiles, protein_seq, model_name, models):
    """Predict using deep learning models"""
    try:
        # Create data exactly like in training
        data = smiles_to_graph(smiles)
        data.fp = torch.from_numpy(morgan_fp(smiles)).float().unsqueeze(0)
        data.aac = torch.from_numpy(protein_aac(protein_seq)).float().unsqueeze(0)
        data.pcp = torch.from_numpy(protein_pcp(protein_seq)).float().unsqueeze(0)
        data.protein_seq = protein_seq
        data.y = torch.tensor(1.0, dtype=torch.float)  # dummy label
        
        # Create a DataLoader batch (like during training)
        from torch_geometric.loader import DataLoader
        loader = DataLoader([data], batch_size=1, shuffle=False)
        batch = next(iter(loader))
        
        # Move to device
        batch = batch.to(device)
        
        # Predict
        model = models[model_name]
        with torch.no_grad():
            logits = model(batch)
            sigmoid_output = torch.sigmoid(logits)
            
            # Handle both scalar and tensor outputs
            if sigmoid_output.shape == ():  # 0-dimensional (scalar)
                prob = sigmoid_output.cpu().numpy().item()
            else:
                prob = sigmoid_output.cpu().numpy()[0]
            
            pred = int(prob >= 0.5)
        
        return prob, pred
        
    except Exception as e:
        st.error(f"Error in deep learning prediction: {e}")
        import traceback
        traceback.print_exc()
        return None, None

# ===============================
# MOLECULE DRAWING HELPERS
# ===============================

def generate_smiles_from_structure(structure_type, chain_length, is_branch,
                                   add_oh, add_nh2, add_cooh, add_ch3, add_cl, add_br, add_f, add_no2, add_cn):
    """Generate SMILES from structure selection"""
    
    # Base structures
    base_structures = {
        "Simple Chain": "C" * chain_length,
        "Benzene Ring": "c1ccccc1",
        "Pyridine": "c1ccncc1",
        "Pyrimidine": "c1cncnc1",
        "Imidazole": "c1c[nH]nc1",
        "Custom": "C" * chain_length
    }
    
    smiles = base_structures.get(structure_type, "C" * chain_length)
    
    # Add functional groups (simplified logic)
    functional_groups = []
    
    if add_oh:
        functional_groups.append("O")
    if add_nh2:
        functional_groups.append("N")
    if add_cooh:
        functional_groups.append("C(=O)O")
    if add_ch3:
        functional_groups.append("C")
    if add_cl:
        functional_groups.append("Cl")
    if add_br:
        functional_groups.append("Br")
    if add_f:
        functional_groups.append("F")
    if add_no2:
        functional_groups.append("N(=O)=O")
    if add_cn:
        functional_groups.append("C#N")
    
    # Simple attachment (this is a basic implementation)
    if functional_groups and structure_type != "Simple Chain":
        # For ring structures, add one functional group
        smiles += functional_groups[0]
    elif functional_groups:
        # For chains, add functional groups to end
        for fg in functional_groups[:2]:  # Limit to avoid complexity
            smiles += fg
    
    # Add branching if requested
    if is_branch and chain_length > 2:
        # Add a simple branch
        branch_pos = min(2, len(smiles) - 1)
        smiles = smiles[:branch_pos] + "(C)" + smiles[branch_pos:]
    
    # Validate the generated SMILES
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return smiles
        else:
            # Fallback to simple chain if invalid
            return "C" * chain_length
    except:
        return "C" * chain_length

# ===============================
# MAIN APPLICATION
# ===============================

def main():
    # Header
    st.markdown('<h1 class="main-header">🧬 Compound-Protein Interaction Prediction Portal</h1>', unsafe_allow_html=True)
    
    # Initialize session state for protein input
    if 'protein_input' not in st.session_state:
        st.session_state.protein_input = ""
    if 'smiles_input' not in st.session_state:
        st.session_state.smiles_input = ""
    
    # Device setup
    global device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load models
    with st.spinner("Loading models..."):
        classical_models = load_classical_models()
        dl_models = load_dl_models()
    
    # Sidebar for model selection
    st.sidebar.markdown('<h2 class="sub-header">🤖 Model Selection</h2>', unsafe_allow_html=True)
    
    model_categories = ['Classical ML Models', 'Deep Learning Models']
    selected_category = st.sidebar.selectbox("Select Model Category", model_categories)
    
    if selected_category == 'Classical ML Models':
        available_models = ['SVM (RBF)', 'Random Forest', 'Logistic Regression']
    else:
        available_models = list(dl_models)
        if not available_models:
            st.sidebar.error("No deep learning models were loaded. Check the model files and startup errors.")
            return
    
    selected_model = st.sidebar.selectbox("Select Model", available_models)

    with st.sidebar.expander("Prediction Interpretation and Applicability"):
        st.info(
            "Prediction Interpretation and Applicability FusionCPI provides computational predictions of compound-protein interactions intended to support candidate prioritization, virtual screening, and hypothesis generation. The reliability of individual predictions may vary depending on how closely the submitted compounds and protein sequences relate to the data used for model development. Predictions for inputs that fall outside the applicability domain of the training data should therefore be interpreted with caution. The current FusionCPI framework does not explicitly estimate predictive uncertainty; consequently, the prediction scores should be interpreted as computational model outputs rather than experimentally validated confidence measures or quantitative binding affinities. A predicted interaction should not be considered definitive evidence of biological activity or compound-protein binding, and experimental validation is recommended before drawing biological, pharmacological, or therapeutic conclusions."
        )
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">🧪 Compound Input</h2>', unsafe_allow_html=True)
        
        # Initialize smiles_input from session state
        smiles_input = st.session_state.smiles_input
        
        input_method = st.radio("Input Method", ["SMILES String", "Draw Molecule"])
        
        if input_method == "SMILES String":
            smiles_input = st.text_area(
                "Enter SMILES String:",
                value=st.session_state.smiles_input,
                placeholder="e.g., CC(C)OC(=O)N1CCC(N2C(=O)c3ccccc3C2=O)CC1",
                height=100,
                key="smiles_text_area"
            )
            # Update session state if user manually enters SMILES
            if smiles_input != st.session_state.smiles_input:
                st.session_state.smiles_input = smiles_input
        else:
            st.markdown("### 🎨 Draw Molecule")
            st.markdown("Build your molecule using the options below:")
            
            # Molecule drawing interface
            with st.expander("🧬 Build Molecule Structure", expanded=True):
                # Basic structure selection
                structure_type = st.selectbox(
                    "Select Base Structure:",
                    ["Simple Chain", "Benzene Ring", "Pyridine", "Pyrimidine", "Imidazole", "Custom"]
                )
                
                # Add functional groups
                st.markdown("**Add Functional Groups:**")
                col_a, col_b, col_c = st.columns(3)
                
                with col_a:
                    add_oh = st.checkbox("Hydroxyl (-OH)")
                    add_nh2 = st.checkbox("Amino (-NH₂)")
                    add_cooh = st.checkbox("Carboxyl (-COOH)")
                
                with col_b:
                    add_ch3 = st.checkbox("Methyl (-CH₃)")
                    add_cl = st.checkbox("Chlorine (-Cl)")
                    add_br = st.checkbox("Bromine (-Br)")
                
                with col_c:
                    add_f = st.checkbox("Fluorine (-F)")
                    add_no2 = st.checkbox("Nitro (-NO₂)")
                    add_cn = st.checkbox("Cyano (-CN)")
                
                # Chain properties
                st.markdown("**Chain Properties:**")
                chain_length = st.slider("Carbon Chain Length:", 1, 10, 3)
                is_branch = st.checkbox("Add Branching")
                
                # Generate SMILES based on selections
                if st.button("🔬 Generate SMILES"):
                    smiles_input = generate_smiles_from_structure(
                        structure_type, chain_length, is_branch,
                        add_oh, add_nh2, add_cooh, add_ch3, add_cl, add_br, add_f, add_no2, add_cn
                    )
                    if smiles_input:
                        st.session_state.smiles_input = smiles_input  # Store in session state
                        st.success(f"Generated SMILES: `{smiles_input}`")
                    else:
                        st.error("Could not generate SMILES with selected options. Please try different combinations.")
                
                # Show some example molecules
                st.markdown("**Or try these example molecules:**")
                example_col1, example_col2, example_col3 = st.columns(3)
                
                with example_col1:
                    if st.button("💊 Aspirin"):
                        st.session_state.smiles_input = "CC(=O)OC1=CC=CC=C1C(=O)O"
                        st.session_state.protein_input = "MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL"
                        smiles_input = st.session_state.smiles_input
                        st.success("Loaded Aspirin + Kinase Protein!")
                
                with example_col2:
                    if st.button("🧴 Caffeine"):
                        st.session_state.smiles_input = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
                        st.session_state.protein_input = "MAEPRQEFEVMEDHAGTYGLGDRKDQGGYTMHQDQEGDTDAGLKESPLQTPTEDGSEEPGSETSDAKSTPTAEDVTAPLVDEGAPGKQAAAQPHTEIPEGTTAEEAGIGDTPSLEDEAAGHVTQEPESGKVVQEGFLREPGPPGLSHQLMSGMPGAPLLPEGPREATRQPSGTGPEDTEGGRHAPELLKHQLLGDLHQEGPPLKGAGGKERPGSKEEVDEDRDVDESSPQDSPPSKASPAQDGRPPQTAAREATSIPGFPAEGAIPLPVDFLSKVSTEIPASEPDGPSVGRAKGQDAPLEFTFHVEITPNVQKEQAHSEEHLGRAAFPGAPGEGPEARGPSLGEDTKEADLPEPSEKQPAAAPRGKPVSRVPQLKARMVSKSKDGTGSDDKKAKTSTRSSAKTLKNRPCLSPKHPTPGSSDPLIQPSSPAVCPEPPSSPKYVSSVTSRTGSSGAKEMKLKGADGKTKIATPRGAAPPGQKGQANATRIPAKTPPAPKTPPSSGEPPKSGDRSGYSSPGSPGTPGSRSRTPSLPTPPTREPKKVAVVRTPPKSPSSAKSRLQTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSKDNIKHVPGGGSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIETHKLTFRENAKAKTDHGAEIVYKSPVVSGDTSPRHLSNVSSTGSIDMVDSPQLATLADEVSASLAKQGL"
                        smiles_input = st.session_state.smiles_input
                        st.success("Loaded Caffeine + Tau Protein!")
                
                with example_col3:
                    if st.button("🧬 Sample Drug"):
                        st.session_state.smiles_input = "N[C@@H](Cc1ccc(Br)cc1)C(=O)NO"
                        st.session_state.protein_input = "MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL"
                        smiles_input = st.session_state.smiles_input
                        st.success("Loaded Sample Drug + Kinase Protein!")
                
                # Add more examples from dataset
                st.markdown("**More examples from breast cancer dataset:**")
                sample_col1, sample_col2 = st.columns(2)
                
                with sample_col1:
                    if st.button("🔬 Sample 1"):
                        st.session_state.smiles_input =  "CC[C@@H](CS(=O)(=O)CC1(C)COC1)N1[C@@H]([C@H](C[C@](C)(CC(O)=O)C1=O)c1cccc(Cl)c1)c1ccc(Cl)cc1"  #"N[C@@H](Cc1ccc(Br)cc1)C(=O)NO" #FC(F)(F)C(=O)c1ccncc1NC(=O)c1ccnc(NC(=O)C2CC2)c1"
                        st.session_state.protein_input = "MCNTNMSVPTDGAVTTSQIPASEQETLVRPKPLLLKLLKSVGAQKDTYTMKEVLFYLGQYIMTKRLYDEKQQHIVYCSNDLLGDLFGVPSFSVKEHRKIYTMIYRNLVVVNQQESSDSGTSVSENRCHLEGGSDQKDLVQELQEEKPSSSHLVSRPSTSSRRRAISETEENSDELSGERQRKRHKSDSISLSFDESLALCVIREICCERSSSSESTGTPSNPDLDAGVSEHSGDWLDQDSVSDQFSVEFEVESLDSEDYSLSEEGQELSDEDDEVYQVTVYQAGESDTDSFEEDPEISLADYWKCTSCNEMNPPLPSHCNRCWALRENWLPEDKGKDKGEISEKAKLENSTQAEEGFDVPDCKKTIVNDSRESCVEENDDKITQASQSQESEDYSQPSTSSSIIYSSQEDVKEFEREETQDKEESVESSLPLNAIEPCVICQGRPKNGCIVHGKTGHLMACFTCAKKLKKRNKPCPVCRQPIQMIVLTYFP"  #"MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL" #"MAEPRQEFEVMEDHAGTYGLGDRKDQGGYTMHQDQEGDTDAGLKESPLQTPTEDGSEEPGSETSDAKSTPTAEDVTAPLVDEGAPGKQAAAQPHTEIPEGTTAEEAGIGDTPSLEDEAAGHVTQEPESGKVVQEGFLREPGPPGLSHQLMSGMPGAPLLPEGPREATRQPSGTGPEDTEGGRHAPELLKHQLLGDLHQEGPPLKGAGGKERPGSKEEVDEDRDVDESSPQDSPPSKASPAQDGRPPQTAAREATSIPGFPAEGAIPLPVDFLSKVSTEIPASEPDGPSVGRAKGQDAPLEFTFHVEITPNVQKEQAHSEEHLGRAAFPGAPGEGPEARGPSLGEDTKEADLPEPSEKQPAAAPRGKPVSRVPQLKARMVSKSKDGTGSDDKKAKTSTRSSAKTLKNRPCLSPKHPTPGSSDPLIQPSSPAVCPEPPSSPKYVSSVTSRTGSSGAKEMKLKGADGKTKIATPRGAAPPGQKGQANATRIPAKTPPAPKTPPSSGEPPKSGDRSGYSSPGSPGTPGSRSRTPSLPTPPTREPKKVAVVRTPPKSPSSAKSRLQTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSKDNIKHVPGGGSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIETHKLTFRENAKAKTDHGAEIVYKSPVVSGDTSPRHLSNVSSTGSIDMVDSPQLATLADEVSASLAKQGL"
                        smiles_input = st.session_state.smiles_input
                        st.success("Loaded positive interaction sample!")
                
                with sample_col2:
                    if st.button("🧪 Sample 2 "):
                        st.session_state.smiles_input = "CC(C)(C)OC(=O)Nc1ccc(cc1)-c1cn(CCC[C@H](NC(=O)OCC2c3ccccc3-c3ccccc23)C(O)=O)nn1"
                        st.session_state.protein_input = "MSAIQAAWPSGTECIAKYNFHGTAEQDLPFCKGDVLTIVAVTKDPNWYKAKNKVGREGIIPANYVQKREGVKAGTKLSLMPWFHGKITREQAERLLYPPETGLFLVRESTNYPGDYTLCVSCDGKVEHYRIMYHASKLSIDEEVYFENLMQLVEHYTSDADGLCTRLIKPKVMEGTVAAQDEFYRSGWALNMKELKLLQTIGKGEFGDVMLGDYRGNKVAVKCIKNDATAQAFLAEASVMTQLRHSNLVQLLGVIVEEKGGLYIVTEYMAKGSLVDYLRSRGRSVLGGDCLLKFSLDVCEAMEYLEGNNFVHRDLAARNVLVSEDNVAKVSDFGLTKEASSTQDTGKLPVKWTAPEALREKKFSTKSDVWSFGILLWEIYSFGRVPYPRIPLKDVVPRVEKGYKMDAPDGCPPAVYEVMKNCWHLDAAMRPSFLQLREQLEHIKTHELHL"
                        smiles_input = st.session_state.smiles_input
                        st.success("Loaded negative interaction sample!")
            
            # Fallback SMILES input
            if not smiles_input:
                st.markdown("**Or enter SMILES directly:**")
                smiles_input = st.text_area(
                    "Enter SMILES String:",
                    placeholder="e.g., CC(C)OC(=O)N1CCC(N2C(=O)c3ccccc3C2=O)CC1",
                    height=80
                )
        
        # Update smiles_input from session state (important for generated SMILES)
        smiles_input = st.session_state.smiles_input
        
        # Display molecule if SMILES provided
        if smiles_input:
            try:
                mol = Chem.MolFromSmiles(smiles_input)
                if mol is not None:
                    img = Draw.MolToImage(mol, size=(300, 300))
                    st.image(img, caption="Molecule Structure")
                else:
                    st.error("Invalid SMILES string!")
            except Exception as e:
                st.error(f"Error parsing SMILES: {e}")
    
    with col2:
        st.markdown('<h2 class="sub-header">🧬 Protein Input</h2>', unsafe_allow_html=True)

        st.markdown("**Load a sample protein sequence:**")
        sample_col1, sample_col2, sample_col3, sample_col4 = st.columns(4)

        def load_sample_protein(gene_name):
            sequence = SAMPLE_PROTEINS[gene_name]
            st.session_state.protein_input = sequence
            st.session_state.protein_text_area = sequence
            st.success(f"Loaded {gene_name} sample sequence!")

        with sample_col1:
            st.button(
                "CSK (P41240)",
                key="load_csk",
                on_click=load_sample_protein,
                args=("CSK",),
                use_container_width=True,
            )

        with sample_col2:
            st.button(
                "MC1R (Q01726)",
                key="load_mc1r",
                on_click=load_sample_protein,
                args=("MC1R",),
                use_container_width=True,
            )

        with sample_col3:
            st.button(
                "KCNN4 (O15554)",
                key="load_kcnn4",
                on_click=load_sample_protein,
                args=("KCNN4",),
                use_container_width=True,
            )

        with sample_col4:
            st.button(
                "MAPT (P10636)",
                key="load_mapt",
                on_click=load_sample_protein,
                args=("MAPT",),
                use_container_width=True,
            )

        protein_input = st.text_area(
            "Enter Protein Sequence:",
            value=st.session_state.protein_input,
            placeholder="Enter amino acid sequence (e.g., MKWVTFISLLFLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFS...)",
            height=200,
            key="protein_text_area"
        )
        
        # Update session state if user manually enters protein sequence
        if protein_input != st.session_state.protein_input:
            st.session_state.protein_input = protein_input
        
        # Display protein info
        if protein_input:
            st.info(f"Sequence Length: {len(protein_input)} amino acids")
            
            # Basic composition
            seq = protein_input.upper()
            composition = {aa: seq.count(aa) for aa in AA if seq.count(aa) > 0}
            if composition:
                st.write("**Amino Acid Composition:**")
                comp_df = pd.DataFrame(list(composition.items()), columns=['Amino Acid', 'Count'])
                st.dataframe(comp_df, use_container_width=True)
    
    # Prediction button
    st.markdown("---")
    
    if st.button("🚀 Predict Interaction", use_container_width=True):
        if not smiles_input or not protein_input:
            st.error("Please provide both compound SMILES and protein sequence!")
            return
        
        try:
            mol = Chem.MolFromSmiles(smiles_input)
            if mol is None:
                st.error("Invalid SMILES string!")
                return
        except:
            st.error("Invalid SMILES string!")
            return
        
        if len(protein_input) < 10:
            st.error("Protein sequence too short!")
            return
        
        # Make prediction
        with st.spinner(f"Predicting with {selected_model}..."):
            if selected_category == 'Classical ML Models':
                prob, pred = predict_classical_model(smiles_input, protein_input, selected_model, classical_models)
            else:
                prob, pred = predict_dl_model(smiles_input, protein_input, selected_model, dl_models)
        
        if prob is not None:
            # Display results
            st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Interaction Probability", f"{prob:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                prediction_text = "Interaction" if pred == 1 else "No Interaction"
                st.metric("Prediction", prediction_text)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                confidence = "High" if prob > 0.8 or prob < 0.2 else "Medium" if prob > 0.6 or prob < 0.4 else "Low"
                st.metric("Confidence", confidence)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Visual result
            if pred == 1:
                st.markdown(f'''
                <div class="prediction-result">
                    <h3>🎯 Interaction Detected!</h3>
                    <p>Probability of interaction: <strong>{prob:.1%}</strong></p>
                    <p>Model: <strong>{selected_model}</strong></p>
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown(f'''
                <div class="prediction-result" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
                    <h3>❌ No Interaction Detected</h3>
                    <p>Probability of interaction: <strong>{prob:.1%}</strong></p>
                    <p>Model: <strong>{selected_model}</strong></p>
                </div>
                ''', unsafe_allow_html=True)
            
            # Probability gauge
            st.markdown("### Probability Distribution")
            fig_col1, fig_col2 = st.columns([2, 1])
            
            with fig_col1:
                import plotly.graph_objects as go
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = prob * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Interaction Probability (%)"},
                    delta = {'reference': 50},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 25], 'color': "lightgray"},
                            {'range': [25, 50], 'color': "gray"},
                            {'range': [50, 75], 'color': "lightblue"},
                            {'range': [75, 100], 'color': "blue"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                ))
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with fig_col2:
                st.markdown("#### Model Information")
                st.info(f"**Category:** {selected_category}\n\n**Model:** {selected_model}\n\n**Device:** {device}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🧬 Compound-Protein Interaction Prediction Portal</p>
        <p>Built with Streamlit, PyTorch, and RDKit</p>
        <p>Supports multiple ML and DL models for accurate CPI prediction</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

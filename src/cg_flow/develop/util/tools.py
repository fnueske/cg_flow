from sklearn.mixture import GaussianMixture

import torch
import torch.distributions as dist

class PyTorchGMM(torch.nn.Module):
    def __init__(self, n_components, dim):
        super().__init__()
        self.n_components = n_components
        self.dim = dim
        
        # Mixture weights (logits)
        self.mix_logits = torch.nn.Parameter(torch.ones(n_components))
        
        # Means for each component
        self.means = torch.nn.Parameter(torch.randn(n_components, dim))
        
        # Log standard deviations (ensures positivity after exponentiation)
        self.log_stds = torch.nn.Parameter(torch.zeros(n_components, dim))

    def get_distribution(self):
        # Mixing distribution
        mix = dist.Categorical(logits=self.mix_logits)
        
        # Component distribution (independent normal distributions per dimension)
        comp = dist.Independent(dist.Normal(self.means, torch.exp(self.log_stds)), 1)
        
        # Combined GMM
        return dist.MixtureSameFamily(mix, comp)

    def forward(self, x):
        gmm = self.get_distribution()
        # Returns the log-likelihood of the data points
        return gmm.log_prob(x)

def GaussianMixtureModel_Torch(x, n_components=20):
    
    dim = x.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model and optimizer
    model = PyTorchGMM(n_components=n_components, dim=dim).to(device).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Training loop
    for epoch in range(200):
        optimizer.zero_grad()
        # We maximize log-likelihood, so we minimize negative log-likelihood
        loss = -model(x).mean() 
        loss.backward()
        optimizer.step()

    return model

def GaussianMixtureModel(x):

    gmm = GaussianMixture(n_components=20).fit(x)
    
    return gmm


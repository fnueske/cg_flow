import argparse
from pathlib import Path
from src.preprocessing import get_preprocessor
from src.analysis.gedmd import run_gedmd
import src.plotting as plot

def main(config_path: str):
    # 1. Load config
    config = load_config_pydantic(config_path)
    
    # Calculate physical constants
    beta = 1 / (8.314462618e-3 * config.temperature)
    config.diff_const = 2 / beta / config.gamma
    config.beta = beta

    # Setup directories dynamically
    Path(f"figures/{config.example}").mkdir(parents=True, exist_ok=True)
    Path(f"results/{config.example}").mkdir(parents=True, exist_ok=True)

    # 2. DYNAMIC PREPROCESSING
    # Automatically picks AibPreprocessor, AlaninePreprocessor, etc. based on config.example
    preprocessor = get_preprocessor(config.example)
    coords, diff_mat = preprocessor.process(config)
    
    print(f"Data ready for {config.example}: Coords shape {coords.shape}, Diff shape {diff_mat.shape}")

    # 3. ANALYSIS (Runs identically regardless of system!)
    results = run_gedmd(coords, diff_mat, config)

    # 4. PLOTTING & SAVING
    fig_dir = Path(f"figures/{config.example}")
    plot.plot_pcca_clusters(results['cg_data'], results['chi'], fig_dir / "pcca.png")
    
    out_file = Path(config.data_path) / f"{config.example}_gedmd.npz"
    np.savez(out_file, **results)
    print(f"Done processing {config.example}!")

if __name__ == "__main__":
    # You can now easily switch systems via CLI arguments or config files!
    # e.g.: python main.py --config config/setting_alanine.json
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/setting_aib.json")
    args = parser.parse_args()
    
    main(args.config)
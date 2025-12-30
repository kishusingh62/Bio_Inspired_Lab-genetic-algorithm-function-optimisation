import json
import h5py
import os

def fix_model_config(filename):
    print(f"Opening model file: {filename}")
    if not os.path.exists(filename):
        print(f"Error: {filename} not found")
        return

    try:
        with h5py.File(filename, 'r+') as f:
            # Check if model_config exists in attributes
            if 'model_config' not in f.attrs:
                print("Error: 'model_config' attribute not found in H5 file")
                return
            
            model_config_raw = f.attrs['model_config']
            # Handle both string and bytes
            if isinstance(model_config_raw, bytes):
                model_config_raw = model_config_raw.decode('utf-8')
            
            config = json.loads(model_config_raw)
            modified = False
            
            # Navigate through the config to find LSTM layers
            # Structure for Sequential models: config['config']['layers']
            layers = config.get('config', {}).get('layers', [])
            for layer in layers:
                if layer.get('class_name') == 'LSTM':
                    layer_config = layer.get('config', {})
                    if 'time_major' in layer_config:
                        print(f"Found 'time_major' in LSTM layer '{layer_config.get('name')}'. Removing...")
                        del layer_config['time_major']
                        modified = True
            
            if modified:
                f.attrs['model_config'] = json.dumps(config).encode('utf-8')
                print("✓ Model configuration successfully patched.")
            else:
                print("No 'time_major' argument found in LSTM layers. No patch needed.")
                
    except Exception as e:
        print(f"An error occurred while patching: {e}")

if __name__ == "__main__":
    model_path = os.path.join('models', 'imdb_sentiment_lstm_model.h5')
    fix_model_config(model_path)

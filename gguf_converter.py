import os
import subprocess
import logging
import platform
import argparse
from pathlib import Path
from config import TrainingConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GGUFConverter:
    def __init__(self, config=None):
        self.config = config or TrainingConfig()
        self.system = platform.system()
        self.llama_cpp_path = self._find_llama_cpp()
    
    def _find_llama_cpp(self):
        """Find llama.cpp installation"""
        possible_paths = [
            "./llama.cpp",
            "../llama.cpp",
            "llama.cpp",
            os.path.expanduser("~/llama.cpp"),
            "/usr/local/bin",
            "/opt/llama.cpp"
        ]
        
        for path in possible_paths:
            if os.path.exists(os.path.join(path, "llama-convert.py")):
                logger.info(f"Found llama.cpp at: {path}")
                return path
        
        logger.warning("llama.cpp not found in common locations")
        return None
    
    def _get_convert_script_path(self):
        """Get path to conversion script"""
        if self.llama_cpp_path:
            convert_script = os.path.join(self.llama_cpp_path, "convert.py")
            if os.path.exists(convert_script):
                return convert_script
            
            convert_script = os.path.join(self.llama_cpp_path, "llama-convert.py")
            if os.path.exists(convert_script):
                return convert_script
        
        if os.path.exists("convert.py"):
            return "convert.py"
        
        logger.error("Conversion script not found")
        return None
    
    def _get_quantize_executable(self):
        """Get path to quantization executable"""
        if self.system == "Windows":
            exe_name = "llama-quantize.exe"
        else:
            exe_name = "llama-quantize"
        
        if self.llama_cpp_path:
            quantize_exe = os.path.join(self.llama_cpp_path, exe_name)
            if os.path.exists(quantize_exe):
                return quantize_exe
        
        if os.path.exists(exe_name):
            return exe_name
        
        logger.error(f"Quantization executable ({exe_name}) not found")
        return None
    
    def convert_to_gguf(self, model_path=None, output_path=None):
        """Convert PyTorch/Safetensors model to GGUF format"""
        if model_path is None:
            model_path = self.config.merged_model_dir
        if output_path is None:
            output_path = os.path.join(self.config.gguf_output_dir, "model.gguf")
        
        logger.info(f"Converting model from {model_path} to GGUF format...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
        
        convert_script = self._get_convert_script_path()
        if not convert_script:
            raise FileNotFoundError("llama.cpp conversion script not found. Please install llama.cpp.")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        cmd = [
            "python", convert_script,
            model_path,
            "--outfile", output_path,
            "--outtype", "f16"
        ]
        
        logger.info(f"Running conversion command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info("Model conversion to GGUF completed successfully")
            logger.info(f"GGUF model saved at: {output_path}")
            
            if result.stdout:
                logger.debug(f"Conversion output: {result.stdout}")
            
            return output_path
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Conversion failed: {e}")
            logger.error(f"Error output: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during conversion: {e}")
            raise
    
    def quantize_gguf(self, input_path, output_path=None, quantization_level=None):
        """Quantize GGUF model"""
        if quantization_level is None:
            quantization_level = self.config.quantization_level
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(input_path))[0]
            output_path = os.path.join(
                os.path.dirname(input_path),
                f"{base_name}-{quantization_level}.gguf"
            )
        
        logger.info(f"Quantizing GGUF model with level: {quantization_level}")
        
        quantize_exe = self._get_quantize_executable()
        if not quantize_exe:
            raise FileNotFoundError("llama-quantize executable not found. Please build llama.cpp.")
        
        cmd = [quantize_exe, input_path, output_path, quantization_level]
        
        logger.info(f"Running quantization command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info("Model quantization completed successfully")
            logger.info(f"Quantized model saved at: {output_path}")
            
            if result.stdout:
                logger.debug(f"Quantization output: {result.stdout}")
            
            file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            logger.info(f"Final model size: {file_size_mb:.1f} MB")
            
            return output_path
            
        except subprocess.CalledProcessError as e:
            logger.error(f"Quantization failed: {e}")
            logger.error(f"Error output: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during quantization: {e}")
            raise
    
    def convert_and_quantize(self, model_path=None, quantization_level=None):
        """Complete conversion pipeline: PyTorch -> GGUF -> Quantized GGUF"""
        if model_path is None:
            model_path = self.config.merged_model_dir
        if quantization_level is None:
            quantization_level = self.config.quantization_level
        
        logger.info("Starting complete GGUF conversion and quantization pipeline...")
        
        base_gguf_path = os.path.join(self.config.gguf_output_dir, "model-f16.gguf")
        
        gguf_path = self.convert_to_gguf(model_path, base_gguf_path)
        
        quantized_path = self.quantize_gguf(gguf_path, quantization_level=quantization_level)
        
        logger.info("Complete GGUF conversion pipeline finished successfully!")
        logger.info(f"Final quantized model: {quantized_path}")
        
        return quantized_path
    
    def validate_requirements(self):
        """Validate that required tools are available"""
        logger.info("Validating GGUF conversion requirements...")
        
        issues = []
        
        if not self._get_convert_script_path():
            issues.append("llama.cpp conversion script (convert.py) not found")
        
        if not self._get_quantize_executable():
            issues.append("llama-quantize executable not found")
        
        if issues:
            logger.error("GGUF conversion requirements not met:")
            for issue in issues:
                logger.error(f"  - {issue}")
            
            logger.info("\nTo fix these issues:")
            logger.info("1. Install llama.cpp from: https://github.com/ggerganov/llama.cpp")
            logger.info("2. Build the quantization tools (see llama.cpp README)")
            logger.info("3. Ensure tools are in PATH or in project directory")
            
            return False
        
        logger.info("✓ All GGUF conversion requirements are met")
        return True

def main():
    """Main function for GGUF conversion"""
    parser = argparse.ArgumentParser(description="Convert model to GGUF format")
    parser.add_argument("--model_path", type=str, default="./merged_model",
                       help="Path to merged model")
    parser.add_argument("--output_dir", type=str, default="./gguf_models",
                       help="Output directory for GGUF models")
    parser.add_argument("--quantization", type=str, default="Q4_K_M",
                       choices=["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_K"],
                       help="Quantization level")
    parser.add_argument("--validate", action="store_true",
                       help="Only validate requirements")
    
    args = parser.parse_args()
    
    config = TrainingConfig()
    config.merged_model_dir = args.model_path
    config.gguf_output_dir = args.output_dir
    config.quantization_level = args.quantization
    
    converter = GGUFConverter(config)
    
    if args.validate:
        if converter.validate_requirements():
            logger.info("Requirements validation passed!")
            return 0
        else:
            logger.error("Requirements validation failed!")
            return 1
    
    try:
        if not converter.validate_requirements():
            logger.error("Requirements not met. Use --validate to check.")
            return 1
        
        quantized_model = converter.convert_and_quantize()
        logger.info(f"GGUF conversion completed: {quantized_model}")
        return 0
        
    except Exception as e:
        logger.error(f"GGUF conversion failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())
"""
CLIP Encoding Module
Handles text and image encoding using OpenCLIP
"""
import torch
import numpy as np
import open_clip
from typing import List, Union
from PIL import Image
from tqdm import tqdm
import config


class CLIPEncoder:
   
    
    def __init__(self, model_name: str = config.CLIP_MODEL,
                 pretrained: str = config.CLIP_PRETRAINED):
        """
        Initialize CLIP encoder
        
        Args:
            model_name: CLIP model architecture
            pretrained: Pretrained weights
        """
        print(f"🎨 Loading CLIP model: {model_name} ({pretrained})")
        
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        self.model = self.model.to(config.DEVICE)
        self.model.eval()
        
        print(f"✅ CLIP model loaded on {config.DEVICE}")
        
    @torch.no_grad()
    def encode_images(self, images: List[np.ndarray], 
                      batch_size: int = 32) -> np.ndarray:
        """ 
        Returns:
            Image embeddings as numpy array
        """
        all_embeddings = []
        
        print(f"🎨 Encoding {len(images)} images...")
        
        for i in tqdm(range(0, len(images), batch_size), desc="Encoding images"):
            batch = images[i:i + batch_size]
            
            # Preprocess images 
            processed_images = []
            for img in batch:
                # Convert numpy array to PIL Image
                if isinstance(img, np.ndarray):
                    pil_img = Image.fromarray(img)
                else:
                    pil_img = img
                
                # Preprocess
                processed = self.preprocess(pil_img)
                processed_images.append(processed)
            
            # Stack and move to device
            image_tensor = torch.stack(processed_images).to(config.DEVICE)
            
            # Encode
            embeddings = self.model.encode_image(image_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            
            all_embeddings.append(embeddings.cpu().numpy())
        
        # Concatenate all embeddings
        final_embeddings = np.vstack(all_embeddings)
        
        print(f"✅ Generated {final_embeddings.shape[0]} image embeddings")
        
        return final_embeddings
    
    @torch.no_grad()
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text to embeddings
        
        Args:
            text: Text string or list of strings
            
        Returns:
            Text embeddings as numpy array
        """
        if isinstance(text, str):
            text = [text]
        
        # Tokenize text
        text_tokens = self.tokenizer(text).to(config.DEVICE)
        
        # Encode
        embeddings = self.model.encode_text(text_tokens)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings.cpu().numpy()
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings
        
        Returns:
            Embedding dimension
        """
        return config.EMBEDDING_DIMENSION
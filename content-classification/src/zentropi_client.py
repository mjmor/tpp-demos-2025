#!/usr/bin/env python3

import os
import requests
import json
from typing import Optional, Dict, Any

class ZentropiClient:
    """Client for interacting with the Zentropi AI API."""
    
    def __init__(self):
        self.api_key = os.getenv('ZENTROPI_API_KEY')
        if not self.api_key:
            raise ValueError("ZENTROPI_API_KEY environment variable is required")
        
        self.base_url = "https://api.zentropi.ai"
        self.label_endpoint = f"{self.base_url}/v1/label"
        
    def classify_content(
        self, 
        content_text: str, 
        criteria_text: Optional[str] = None,
        labeler_id: Optional[str] = None,
        model: str = "cope-latest"
    ) -> Dict[str, Any]:
        """
        Classify content using the Zentropi API.
        
        Args:
            content_text: Text content to classify
            criteria_text: Optional classification criteria
            labeler_id: Optional specific labeler ID
            model: Evaluation model (default: "cope-latest")
            
        Returns:
            Dictionary containing label, confidence, and compute_time
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "content_text": content_text,
            "model": model
        }
        
        if criteria_text:
            payload["criteria_text"] = criteria_text
        if labeler_id:
            payload["labeler_id"] = labeler_id
            
        try:
            response = requests.post(
                self.label_endpoint,
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"API request failed: {e}")
            return {"error": str(e)}

def main():
    """Example usage of the ZentropiClient."""
    try:
        client = ZentropiClient()
        
        # Example social media content classification
        test_content = "This movie was absolutely terrible! Worst acting I've ever seen."
        criteria = "Classify as positive or negative sentiment"
        
        print(f"Classifying content: {test_content}")
        print(f"Criteria: {criteria}")
        print("-" * 50)
        
        result = client.classify_content(
            content_text=test_content,
            criteria_text=criteria
        )
        
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Label: {result.get('label', 'N/A')}")
            print(f"Confidence: {result.get('confidence', 'N/A')}")
            print(f"Compute Time: {result.get('compute_time', 'N/A')} seconds")
            
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Make sure to source config/secrets.env first")

if __name__ == "__main__":
    main()
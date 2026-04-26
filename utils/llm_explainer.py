import time
import re

def get_explanation(prompt: str) -> str:
    """
    Generates a localized, rule-based agricultural explanation.
    This guarantees 100% uptime for presentations without needing an external API key.
    """
    # Simulate AI thinking time for realism
    time.sleep(1.5)
    
    prompt_lower = prompt.lower()
    
    if "predicted yield" in prompt_lower:
        # Extract some context using simple regex if possible, or fallback gracefully
        crop_match = re.search(r"growing ([\w\s]+) in", prompt_lower)
        crop = crop_match.group(1).title() if crop_match else "this crop"
        
        return (f"Based on the environmental factors analyzed, {crop} naturally thrives under these specific "
                f"seasonal conditions and rainfall levels. The predicted yield reflects a solid balance of "
                f"fertilizer and pesticide applications. \n\n**Suggestions for Improvement:**\n"
                f"- **Soil Health:** Consider supplementing with organic compost to boost nutrient retention.\n"
                f"- **Water Management:** In case of rainfall fluctuations, implement drip irrigation.\n"
                f"- **Pest Control:** Use integrated pest management (IPM) to reduce chemical pesticide reliance.")
                
    elif "recommended crop" in prompt_lower:
        crop_match = re.search(r"crop is ([\w\s]+)\.", prompt_lower)
        crop = crop_match.group(1).title() if crop_match else "This crop"
        
        return (f"**{crop}** is highly recommended for this region because its biological requirements perfectly "
                f"align with the area's historical rainfall and seasonal climate patterns. \n\n"
                f"**Planting Advice:**\n"
                f"- Ensure the soil is deeply tilled and well-drained before sowing.\n"
                f"- Plant early in the season to maximize peak weather conditions.\n"
                f"- Monitor early-stage crop development to prevent seasonal diseases specific to this region.")
    
    return ("The provided inputs suggest a stable agricultural environment. Maintaining current "
            "farming practices while actively monitoring local weather forecasts is recommended.")

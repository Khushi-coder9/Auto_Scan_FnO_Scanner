"""
Ranking module for combining and sorting trading opportunities.
"""

from typing import List, Dict, Any


def get_top_opportunities(index_list: List[Dict[str, Any]], stock_list: List[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    """
    Combine index and stock opportunities and return top N ranked by confidence.
    
    Args:
        index_list: List of index opportunity dictionaries
        stock_list: List of stock opportunity dictionaries  
        limit: Number of top opportunities to return (default: 10)
    
    Returns:
        List of top N opportunities sorted by confidence (descending)
    """
    # Combine both lists
    combined = []
    
    # Add type information to each opportunity
    for opp in index_list:
        opp_with_type = opp.copy()
        opp_with_type['opportunity_type'] = 'INDEX'
        combined.append(opp_with_type)
    
    for opp in stock_list:
        opp_with_type = opp.copy()
        opp_with_type['opportunity_type'] = 'STOCK'
        combined.append(opp_with_type)
    
    # Sort by confidence score (descending), then by raw_score as tiebreaker
    sorted_combined = sorted(
        combined, 
        key=lambda x: (
            float(x.get('confidence', 0)), 
            float(x.get('raw_score', 0))
        ), 
        reverse=True
    )
    
    # Return top N
    return sorted_combined[:limit]


def format_opportunity_for_display(opp: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format opportunity for consistent display across tables.
    """
    return {
        'symbol': opp.get('symbol', '—'),
        'signal': opp.get('signal', '—'),
        'spot_price': opp.get('spot_price', '—'),
        'strike_price': opp.get('strike_price', '—'),
        'premium': opp.get('premium_price', '—'),
        'lot_size': opp.get('lot_size', '—'),
        'confidence': opp.get('confidence', '—'),
        'opportunity_type': opp.get('opportunity_type', '—'),
        'raw_score': opp.get('raw_score', '—'),
        'segment': opp.get('segment', '—'),
        'selected_iv': opp.get('selected_iv', '—'),
        'pcr': opp.get('pcr', '—'),
        'expiry': opp.get('expiry', '—'),
        'time': opp.get('strike_time') or opp.get('timestamp', '—')
    }

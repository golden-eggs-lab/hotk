"""
Unified role-to-address mapping for FedTopK.

Handles the workers-first address list format from regen_yaml.sh and docker-compose.yml,
ensuring correct mapping between internal role numbers and network addresses.
"""

import os
from typing import List, Tuple


def parse_address_list(
    address_roots: List[str],
    num_parties: int,
    num_workers: int,
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """
    Parse address list and create role->address mapping.
    
    Args:
        address_roots: List of container names or hostnames from command line
        num_parties: Number of party roles
        num_workers: Number of worker roles
        
    Returns:
        Tuple of (allAddresses, roles):
        - allAddresses: List of (host, port) tuples indexed by role_number
        - roles: List of role names indexed by role_number
        
    Address list format detection:
        - workers-first: worker-1, worker-2, ..., party-1, party-2, ..., moderator
        - parties-first (legacy): party-1, party-2, ..., worker-1, worker-2, ..., moderator
        
    Internal role numbering:
        - Parties: role 0 to (num_parties - 1)
          - role 1 is "query_originator"
        - Workers: role num_parties to (num_parties + num_workers - 1)
          - role num_parties is "moderator"
    """
    
    # Detect format by checking first element
    if len(address_roots) == 0:
        raise ValueError("address_roots cannot be empty")
    
    def _parse_addr(addr: str, default_port: int) -> Tuple[str, int]:
        """Parse address; if 'host:port' format (port numeric), use it; else use default_port."""
        if ':' in addr:
            parts = addr.rsplit(':', 1)
            if len(parts) == 2 and parts[1].isdigit():
                return (parts[0], int(parts[1]))
        return (addr, default_port)

    first_addr = address_roots[0].lower()
    # Optional explicit override for deployments that pass raw IPs (no role labels)
    order_override = os.environ.get("FEDTOPK_ADDRESS_ORDER", "").strip().lower()
    if order_override in ("workers-first", "workers_first"):
        is_workers_first = True
    elif order_override in ("parties-first", "parties_first"):
        is_workers_first = False
    else:
        # host:port format (e.g. 127.0.0.1:2001) implies workers-first
        # pure hostnames/IPs without labels fallback to workers-first (regen_yaml default)
        is_workers_first = 'worker' in first_addr or ':' in first_addr or 'party' not in first_addr

    # Initialize output structures
    num_participants = num_parties + num_workers + 1
    allAddresses = [None] * num_participants
    roles = [None] * num_participants
    
    if is_workers_first:
        # workers-first format (from regen_yaml.sh):
        # address_roots = [worker-1, ..., worker-N, party-1, ..., party-M, moderator]
        
        # Map workers (internal role num_parties to num_parties+num_workers-1)
        for w_idx in range(num_workers):
            addr_idx = w_idx  # Position in address_roots
            internal_role = num_parties + w_idx  # Internal role number
            host, port = _parse_addr(address_roots[addr_idx], 2000)
            allAddresses[internal_role] = (host, port)
            
            # First worker (at num_parties) is moderator
            if internal_role == num_parties:
                roles[internal_role] = 'moderator'
            else:
                roles[internal_role] = 'worker'
        
        # Map parties (internal role 0 to num_parties-1)
        for p_idx in range(num_parties):
            addr_idx = num_workers + p_idx  # Position in address_roots (after workers)
            internal_role = p_idx  # Internal role number
            host, port = _parse_addr(address_roots[addr_idx], 2000)
            allAddresses[internal_role] = (host, port)
            
            # Second party (role 1) is query_originator
            if internal_role == 1:
                roles[internal_role] = 'query_originator'
            else:
                roles[internal_role] = 'party'
        
        # Manager (last element in address_roots, last internal role)
        manager_addr_idx = num_workers + num_parties
        manager_role = num_participants - 1
        
        if manager_addr_idx < len(address_roots):
            host, port = _parse_addr(address_roots[manager_addr_idx], 3999)
            allAddresses[manager_role] = (host, port)
            roles[manager_role] = 'manager'

    else:
        # parties-first format (legacy):
        # address_roots = [party-1, ..., party-M, worker-1, ..., worker-N, moderator]
        
        # Map parties (internal role 0 to num_parties-1)
        for p_idx in range(num_parties):
            addr_idx = p_idx
            internal_role = p_idx
            host, port = _parse_addr(address_roots[addr_idx], 2000)
            allAddresses[internal_role] = (host, port)
            
            if internal_role == 1:
                roles[internal_role] = 'query_originator'
            else:
                roles[internal_role] = 'party'
        
        # Map workers (internal role num_parties to num_parties+num_workers-1)
        for w_idx in range(num_workers):
            addr_idx = num_parties + w_idx
            internal_role = num_parties + w_idx
            host, port = _parse_addr(address_roots[addr_idx], 2000)
            allAddresses[internal_role] = (host, port)
            
            if internal_role == num_parties:
                roles[internal_role] = 'moderator'
            else:
                roles[internal_role] = 'worker'
        
        # Manager (last element)
        manager_addr_idx = num_parties + num_workers
        manager_role = num_participants - 1
        
        if manager_addr_idx < len(address_roots):
            host, port = _parse_addr(address_roots[manager_addr_idx], 3999)
            allAddresses[manager_role] = (host, port)
            roles[manager_role] = 'manager'

    # Validate: ensure all roles are assigned
    if None in allAddresses:
        raise ValueError(f"Failed to map all addresses: {allAddresses}")
    if None in roles:
        raise ValueError(f"Failed to map all roles: {roles}")
    
    return allAddresses, roles


def debug_address_mapping(
    address_roots: List[str],
    allAddresses: List[Tuple[str, int]],
    roles: List[str],
    num_parties: int,
    num_workers: int,
) -> str:
    """
    Generate debug output for address mapping.
    
    Returns a formatted string showing the mapping from role numbers to addresses.
    """
    lines = []
    lines.append("=== Address Mapping Debug ===")
    lines.append(f"Input address_roots: {address_roots}")
    lines.append(f"num_parties={num_parties}, num_workers={num_workers}")
    lines.append("\nRole Number -> (Host, Port) [Role Name]:")
    
    for role_num in range(len(allAddresses)):
        host, port = allAddresses[role_num]
        role_name = roles[role_num]
        lines.append(f"  role {role_num:2d} -> ({host:20s}, {port:4d}) [{role_name}]")
    
    return "\n".join(lines)

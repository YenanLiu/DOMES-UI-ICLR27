#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""List AndroidWorld task names from a running environment server."""

import sys
import time
import os


sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from scripts.client import AndroidEnvClient

def main():
    if len(sys.argv) < 2:
        print("ERROR: missing argument", file=sys.stderr)
        print("usage: python3 get_task_list.py <aw_host_url>", file=sys.stderr)
        sys.exit(1)
    
    url = sys.argv[1]
    
    try:
        client = AndroidEnvClient(url)
        
        
        max_wait = 30  
        waited = 0
        while not client.health():
            if waited >= max_wait:
                print(f"ERROR: environment not ready within {max_wait}s: {url}", file=sys.stderr)
                sys.exit(1)
            print(f"waiting for environment: {url}", file=sys.stderr)
            time.sleep(1)
            waited += 1
        
        
        task_list = client.get_suite_task_list(max_index=-1)
        
        
        for task in task_list:
            print(task)
        
        if not task_list:
            print("ERROR: no tasks returned", file=sys.stderr)
            sys.exit(1)
            
    except Exception as e:
        print(f"ERROR: failed to fetch task list: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()


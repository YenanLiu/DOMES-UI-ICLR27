"""Health and reset operations for an externally managed environment."""
import time
import requests

def wait_for_health(client, timeout_minutes=10):
  """Wait for the Android World environment to become healthy for up to 10 minutes."""
  print(f"Waiting for Android World environment to become healthy (timeout: {timeout_minutes} minutes)...")
  start_time = time.time()
  timeout_seconds = timeout_minutes * 60
  retry_interval = 10  # Check every 10 seconds
  
  while True:
    try:
      if client.health():
        elapsed_time = time.time() - start_time
        print(f"Environment is healthy after {elapsed_time:.1f} seconds")
        return True
      else:
        elapsed_time = time.time() - start_time
        if elapsed_time >= timeout_seconds:
          print(f"Timeout reached ({timeout_minutes} minutes). Environment did not become healthy.")
          return False
        print(f"Environment not healthy, waiting {retry_interval} seconds... (elapsed: {elapsed_time:.1f}s)")
        time.sleep(retry_interval)
    except Exception as e:
      elapsed_time = time.time() - start_time
      if elapsed_time >= timeout_seconds:
        print(f"Timeout reached ({timeout_minutes} minutes). Health check failed with error: {e}")
        return False
      print(f"Health check failed with error: {e}, retrying in {retry_interval} seconds... (elapsed: {elapsed_time:.1f}s)")
      time.sleep(retry_interval)



def reset_environment(client):
    """Retry a failed HTTP reset once after the server recovers."""
    try:
        return client.reset(go_home=True)
    except requests.HTTPError as exc:
        if exc.response is None or exc.response.status_code != 500:
            raise
        if not wait_for_health(client, timeout_minutes=1):
            raise
        return client.reset(go_home=True)

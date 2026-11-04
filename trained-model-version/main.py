import os
import sys
import subprocess

def boot_app():
    """Boots the streamline Web App as the primary entry point."""
    print("="*50)
    print("Booting Professional Interview App")
    print("="*50)
    
    app_path = os.path.join("ui", "app.py")
    
    # Safely use python -m streamlit instead of hunting for the .exe path
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path])
    except KeyboardInterrupt:
        print("\n[+] Gracefully shutting down.")
    except Exception as e:
        print(f"\n[!] Error: {e}")

if __name__ == "__main__":
    boot_app()

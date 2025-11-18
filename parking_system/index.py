import cv2
import subprocess

def list_cameras():
    try:
        output = subprocess.check_output(
            'powershell "Get-PnpDevice -Class Camera | Select-Object -Property FriendlyName"', 
            shell=True
        ).decode(errors='ignore')
        print("Detected cameras:")
        print(output)
    except Exception as e:
        print("Error listing cameras:", e)

list_cameras()

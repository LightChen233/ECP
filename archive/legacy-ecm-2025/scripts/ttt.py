import requests


r1 = requests.get('https://api.semanticscholar.org/datasets/v1/release').json()
print(r1[-3:])
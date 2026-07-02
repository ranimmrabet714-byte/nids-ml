import pandas as pd
df = pd.read_csv('data/KDDTest+.txt', header=None)
df.head(50).to_csv('app/test_sample.csv', index=False, header=False)
print('fichier de test cree')
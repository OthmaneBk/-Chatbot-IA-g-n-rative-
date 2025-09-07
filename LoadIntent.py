import json

def LoadIntent():
    data_file = open('intents.json').read()
    intents = json.loads(data_file)
    return intents

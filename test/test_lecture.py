from src import lecture

def testParse_filename():
    print("-----Test de la fonction parse_filename-----")
    filenameParsed = lecture.parse_filename("s01n001.E34")
    return filenameParsed

print(testParse_filename())

def testLoadData():
    print("-----Test de la fonction load_data()-----")
    dictData = lecture.load_data()
    print(dictData["E34"][1][1])

testLoadData()









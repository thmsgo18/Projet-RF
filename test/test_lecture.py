from src import lecture

def testParse_filename():
    filenameParsed = lecture.parse_filename("s01n001.E34")
    print(filenameParsed)

print(testParse_filename())

def testLoadData():
    dictData = lecture.load_data()
    print(dictData["E34"][1][1])

testLoadData()







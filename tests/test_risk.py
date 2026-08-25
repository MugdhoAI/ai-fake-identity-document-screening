from backend.services.risk import score
def test_failure_increases_score():
    value,level,_=score({'checks':[{'status':'FAIL'}],'reasons':['Invalid field']},{'tamper_probability_estimate':0},{'face_count':0})
    assert value>=47 and level in {'MEDIUM','HIGH'}

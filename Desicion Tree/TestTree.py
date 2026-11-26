seminars = [8,5,3,7,3,5,3,8,7,7,3,5]
results = [1,1,1,0,0,0,0,1,1,1,0,1]

for threshold in set(seminars):
    group1 = [x for x,y in zip(results,seminars) if y <= threshold]
    group2 = [x for x,y in zip(results,seminars) if y > threshold]

    if not group1 or not group2:
        continue


    print(f'<={threshold}: {sum(group1)}/{len(group1)} зачет')
    print(f" >{threshold}: {sum(group2)}/{len(group2)} зачет")
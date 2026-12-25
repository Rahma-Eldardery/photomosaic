def verify(best_a,best_b):
    diff = 0 
    for i in range(len(best_a)):
        if best_a[i] != best_b[i]:
            diff += 1
    return diff

if __name__ == "__main__":
    best_a = [1,2,3,4,5]
    best_b = [1,2,0,4,5]
    print(verify(best_a,best_b))
"""Cartesian clearance waypoints; scene collision validation remains required."""
import math

class UnsafeRetreatGeometry(ValueError):
    """Expected rejection of a sampled return path; never execute direct home."""
    pass

def clearance_waypoints(press, approach, clearance, lowering):
    delta=[a-b for a,b in zip(approach[0],press[0])]
    length=math.sqrt(sum(v*v for v in delta))
    if not all(math.isfinite(v) for v in [*delta,clearance,lowering]) or length<1e-6:
        raise ValueError('invalid retreat geometry')
    if clearance < length or lowering < 0:
        raise ValueError('clearance must exceed approach distance; lowering must be nonnegative')
    far=tuple(p+clearance*v/length for p,v in zip(press[0],delta))
    low=(far[0],far[1],far[2]-lowering)
    return [(far,approach[1]),(low,approach[1])]


def _slerp(a, b, t):
    def unit(q):
        n=math.sqrt(sum(x*x for x in q))
        if not math.isfinite(n) or n<1e-9:raise ValueError('invalid quaternion')
        return [x/n for x in q]
    a,b=unit(a),unit(b)
    dot=sum(x*y for x,y in zip(a,b))
    if dot<0:b=[-x for x in b];dot=-dot
    dot=min(1.,max(-1.,dot))
    if dot>.9995:return tuple(unit([(1-t)*x+t*y for x,y in zip(a,b)]))
    angle=math.acos(dot)
    return tuple((math.sin((1-t)*angle)*x+math.sin(t*angle)*y)/math.sin(angle) for x,y in zip(a,b))


def home_blend_waypoints(press, approach, home, clearance):
    """Retract closed, then interpolate toward measured home, including orientation.

    Half-space check covers the EE center only, not full robot collision geometry.
    """
    first=clearance_waypoints(press, approach, clearance, 0)[0]
    axis=[a-b for a,b in zip(approach[0],press[0])]
    n=math.sqrt(sum(x*x for x in axis));axis=[x/n for x in axis]
    home_distance=sum((h-p)*v for h,p,v in zip(home[0],press[0],axis))
    if not math.isfinite(home_distance) or home_distance<clearance:
        raise UnsafeRetreatGeometry(f'home clearance {home_distance:.6f}m < required {clearance:.6f}m')
    result=[first]
    for t in (.35,.70):
        pos=tuple((1-t)*a+t*b for a,b in zip(first[0],home[0]))
        if not all(math.isfinite(x) for x in pos):raise ValueError('invalid home position')
        result.append((pos,_slerp(first[1],home[1],t)))
    return result

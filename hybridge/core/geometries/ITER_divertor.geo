// ITER first wall and divertor with the dome as a separate body and the pumped region below it.
// Poloidal cross-section: x = R, y = Z in metres. ITER.geo is the same wall with the dome attached
// and the pumped region left out; both files share the first wall, the targets and the plates.
//
// Sources
// [1] ITER Organization, first wall and divertor contour ITER_D_2N9J75 v1.7 at 103 C, as stored in the
//     IMAS wall description sample/ITER_wall_ods.json of FUSE.jl,
//     https://github.com/ProjectTorreyPines/FUSE.jl (Apache-2.0). First wall, both vertical targets,
//     both reflector plates and the top of the dome.
// [2] R. A. Pitts, "Power exhaust in ITER II: Divertor", 10th ITER International School, Daejeon,
//     22 January 2019, slides 15 and 16 (SOLPS model of the ITER divertor),
//     https://www.iter.org/sites/default/files/education/[2-2]pitts_IISS__Exhaust_II_22_01_2019_ITER_D_Y3WRYX.pdf
//     Underside of the dome, back of the reflector plates, pumping surface.
// [3] M. Merola, "ITER Plasma Facing Components", same school, 24 January 2019, slides 59 to 67
//     (cassette from the CAD model). Names of the components; the outline was compared with it.
//
// Accuracy
// - Points of [1] are given to 0.1 mm; the arcs fitted to them are within 0.4 mm.
// - Points of [2] were measured in the picture (3 mm per pixel) after a fit of its scale, rotation and
//   origin to the plates and targets of [1]. The plates then agree to 0.5 mm rms and the top of the dome
//   to 5 mm rms; the measured points are good to about 5 mm, the ends of the pumping surface to 10 mm.
// - Targets: [2] draws another contour, probably of the design with carbon targets, with a step of 7 mm
//   in both targets and baffles up to 15 mm away. The straight targets of [1] are used.
//
// X-point and strike points, for orientation (not part of the geometry)
// - SOLPS model of [2]: X-point (5.126, -3.415), strike points (4.223, -3.797) and (5.564, -4.384).
// - 15 MA equilibrium of FUSE.jl, sample/ITER_equilibrium_ods.json: X-point (5.057, -3.324), strike
//   points (4.297, -3.642) and (5.564, -4.429).
// The dome stands on legs, which [2] treats as surfaces with 50 % transparency: from (4.402, -4.107) to
// (4.819, -3.897), and from (5.030, -3.980) to (5.193, -4.424). They are left out here.

SetFactory("OpenCASCADE");
lc = 0.07;  // mesh size for direct use in Gmsh; gmsh_geo_mesh sets its own

// ---- Outer reflector plate and outer vertical target
R_ot = 5.5642;                                      // the outer target is vertical
Point(1) = {5.2723, -4.2608, 0, lc};                // plate, end at the pumped region
Point(2) = {R_ot,   -4.5526, 0, lc};                // corner between plate and target

// ---- Outer baffle: circle tangent to the outer target
r_ob = 0.6480;  R_ob = R_ot + r_ob;  Z_ob = -3.8747;
R_18 = 6.2661;                                      // lower end of the outer wall
Point(101) = {R_ob, Z_ob, 0, lc};                   // centre
Point(3) = {R_ot, Z_ob, 0, lc};                     // tangent point
Point(4) = {R_18, Z_ob + Sqrt(r_ob^2 - (R_18 - R_ob)^2), 0, lc};  // below the end of the wall

// ---- Outer wall: flat panels, blanket rows 18 to 11
Point(5)  = {R_18,   -3.0434, 0, lc};
Point(6)  = {7.2824, -2.2544, 0, lc};
Point(7)  = {7.9002, -1.3372, 0, lc};
Point(8)  = {8.3057, -0.4200, 0, lc};
Point(9)  = {8.3938,  0.6354, 0, lc};
Point(10) = {8.2697,  1.6847, 0, lc};
Point(11) = {7.9062,  2.4647, 0, lc};
Point(12) = {7.4015,  3.1796, 0, lc};
Point(13) = {6.5524,  3.9256, 0, lc};

// ---- Top wall: flat panels, blanket rows 10 to 7
Point(14) = {5.7534,  4.5344, 0, lc};
Point(15) = {4.9354,  4.7196, 0, lc};
Point(16) = {4.3246,  4.3371, 0, lc};
Point(17) = {4.1253,  3.5852, 0, lc};

// ---- Inner wall: flat panels, blanket row 6, then rows 5 to 1 in one vertical line
R_iw = 4.1053;
Point(18) = {R_iw,    2.5719, 0, lc};

// ---- Inner baffle, and inner vertical target tangent to it
r_ib = 0.5158;  R_ib = 4.0108;  Z_ib = -3.0514;
a_it = 64.0*Pi/180;                                 // inclination of the inner target
l_it = 0.6725;                                      // its length
Point(102) = {R_ib, Z_ib, 0, lc};                   // centre
Point(19) = {R_iw, Z_ib + Sqrt(r_ib^2 - (R_iw - R_ib)^2), 0, lc};
R_it = R_ib + r_ib*Sin(a_it);  Z_it = Z_ib - r_ib*Cos(a_it);
Point(20) = {R_it, Z_it, 0, lc};                    // tangent point
Point(21) = {R_it - l_it*Cos(a_it), Z_it - l_it*Sin(a_it), 0, lc};  // corner between target and plate

// ---- Inner reflector plate
Point(22) = {4.4915, -3.9065, 0, lc};               // end at the pumped region

// ---- Top of the dome
r_d = 0.4657;  R_d = 4.8272;  Z_d = -4.1719;
a_in = 113.0*Pi/180;  a_out = 24.0*Pi/180;          // angles of its inner and outer end
Point(103) = {R_d, Z_d, 0, lc};                     // centre
Point(23) = {R_d + r_d*Cos(a_in),  Z_d + r_d*Sin(a_in),  0, lc};
Point(24) = {R_d + r_d*Cos(a_out), Z_d + r_d*Sin(a_out), 0, lc};

// ---- Curves, counterclockwise
Line(1) = {1, 2};                                   // outer reflector plate
Line(2) = {2, 3};                                   // outer target
Circle(3) = {3, 101, 4};                            // outer baffle
Line(4) = {4, 5};                                   // gap between divertor and outer wall
Line(5) = {5, 6};                                   // outer wall, lines 5 to 12
Line(6) = {6, 7};
Line(7) = {7, 8};
Line(8) = {8, 9};
Line(9) = {9, 10};
Line(10) = {10, 11};
Line(11) = {11, 12};
Line(12) = {12, 13};
Line(13) = {13, 14};                                // top wall, lines 13 to 16; gas puff on line 13 in ITER.geo [1]
Line(14) = {14, 15};
Line(15) = {15, 16};
Line(16) = {16, 17};
Line(17) = {17, 18};                                // inner wall, lines 17 and 18
Line(18) = {18, 19};
Circle(19) = {19, 102, 20};                         // inner baffle
Line(20) = {20, 21};                                // inner target
Line(21) = {21, 22};                                // inner reflector plate

// ---- Back of the inner reflector plate
Point(31) = {4.486, -3.964, 0, lc};
Point(32) = {4.462, -4.030, 0, lc};
Point(33) = {4.396, -4.041, 0, lc};
Point(34) = {4.402, -4.107, 0, lc};                 // inner end of the pumping surface
Line(31) = {22, 31};
Line(32) = {31, 32};
Line(33) = {32, 33};
Line(34) = {33, 34};

// ---- Pumping surface, and back of the outer reflector plate
Point(35) = {5.193, -4.424, 0, lc};                 // outer end of the pumping surface
Point(36) = {5.215, -4.413, 0, lc};
Point(37) = {5.203, -4.367, 0, lc};
Point(38) = {5.205, -4.343, 0, lc};
Point(39) = {5.238, -4.296, 0, lc};
Line(35) = {34, 35};                                // pumping surface
Line(36) = {35, 36};
Line(37) = {36, 37};
Line(38) = {37, 38};
Line(39) = {38, 39};
Line(40) = {39, 1};

// ---- Dome body: its top, then the underside from the inner to the outer end
Point(41) = {5.163, -4.021, 0, lc};
Point(42) = {5.125, -4.017, 0, lc};
Point(43) = {5.093, -3.975, 0, lc};
Point(44) = {5.034, -3.949, 0, lc};
Point(45) = {5.030, -3.980, 0, lc};                 // head of the legs, outer side
Point(46) = {4.819, -3.897, 0, lc};                 // head of the legs, inner side
Point(47) = {4.827, -3.872, 0, lc};
Point(48) = {4.782, -3.848, 0, lc};
Point(49) = {4.731, -3.858, 0, lc};
Point(50) = {4.696, -3.843, 0, lc};
Circle(51) = {24, 103, 23};                         // top of the dome
Line(52) = {23, 50};
Line(53) = {50, 49};
Line(54) = {49, 48};
Line(55) = {48, 47};
Line(56) = {47, 46};
Line(57) = {46, 45};
Line(58) = {45, 44};
Line(59) = {44, 43};
Line(60) = {43, 42};
Line(61) = {42, 41};
Line(62) = {41, 24};

Delete { Point{101, 102, 103}; }                    // centres would become nodes outside the mesh

Curve Loop(1) = {1:21, 31:40};                      // wall and pumped region
Curve Loop(2) = {51:62};                            // dome
Plane Surface(1) = {1, 2};
// Every curve is in one group, so .msh files of format 2.2 hold every wall edge once.
Physical Curve("wall", 1) = {1:21, 31:34, 36:40, 51:62};
Physical Curve("pump", 3) = {35};
Physical Surface("interior", 2) = {1};
Mesh.SaveAll = 0;
Mesh.MshFileVersion = 2.2;

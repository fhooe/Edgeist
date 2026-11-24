/* Entry point of the Edgeist application (boards/common/app). */
#ifndef EDGEIST_APP_H
#define EDGEIST_APP_H

#ifdef __cplusplus
extern "C" {
#endif

/* Called once from main() after board_init() and edgeist_net_init(). Returns when the
 * application has nothing left to do; main() then keeps the network alive. */
void edgeist_app_run(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_APP_H */

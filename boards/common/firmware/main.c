/* main() of every board firmware. The board-specific part is board_init() (boards/<name>/board)
 * and the network driver (boards/<name>/network); everything after that is shared. */
#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"

int main(void)
{
    board_init();

    const edgeist_net_config_t network = {
        EDGEIST_BOARD_USE_DHCP,
        { IP_ADDR0, IP_ADDR1, IP_ADDR2, IP_ADDR3 },
        { NETMASK_ADDR0, NETMASK_ADDR1, NETMASK_ADDR2, NETMASK_ADDR3 },
        { GW_ADDR0, GW_ADDR1, GW_ADDR2, GW_ADDR3 },
    };
    (void)edgeist_net_init(&network);

    /* Model check, checkpoints, inference, retraining and, in a cluster build, the distributed
       session. Returns when it has nothing left to do. */
    edgeist_app_run();

    /* Keep the network alive (ping, DHCP renewal). */
    for (;;) {
        edgeist_net_poll();
    }
}
